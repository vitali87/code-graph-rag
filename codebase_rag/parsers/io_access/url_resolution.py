"""One URL lookup shared by READS_FROM, WRITES_TO and FLOWS_TO."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import ASTCacheProtocol
from .constants import (
    CSHARP_REQUEST_URI,
    CSHARP_SEND_ASYNC,
    HTTP_READ_VERBS,
    HTTP_WRITE_VERBS,
    IODirection,
    ResourceKind,
)
from .descriptor import LanguageDescriptor
from .extract import literal_target, target_arg_node
from .go_requests import sent_request
from .models import (
    CSHARP_URL_GRAMMAR,
    GO_URL_GRAMMAR,
    JAVA_URL_GRAMMAR,
    JS_TS_URL_GRAMMAR,
    HandleBinding,
    HandleConstructor,
    IOSink,
    UrlGrammar,
)
from .url_folding import (
    axios_clients,
    axios_request_base,
    client_url,
    imported_url_constants,
    module_url_constants,
    url_target,
)


class RequestUrls:
    def __init__(
        self, paths: Mapping[str, Path], cache: ASTCacheProtocol | None
    ) -> None:
        self._module_paths = paths
        self._ast_cache = cache
        # The module-level string constants of the module last asked about
        # (issue #2521). Callers arrive module by module, so one entry is
        # enough; holding the root keeps its tree alive, so a re-parsed
        # module can never be mistaken for it by a reused node id.
        self._url_constants: tuple[Node, dict[str, str]] | None = None
        self._axios_clients: tuple[Node, dict[str, tuple[Node, Node | None]]] | None = (
            None
        )

    def client_request(
        self,
        node: Node,
        raw: str,
        grammar: UrlGrammar | None,
        import_map: dict[str, str],
    ) -> tuple[IODirection, str] | None:
        if grammar is JS_TS_URL_GRAMMAR:
            return self._axios_request(node, raw, import_map)
        if grammar is GO_URL_GRAMMAR and (
            request := sent_request(node, raw, import_map)
        ):
            direction, target = request
            constants = self.constants(node, grammar, import_map)
            return direction, url_target(target, grammar, constants)
        return None

    def handle_identity(
        self,
        call_node: Node,
        binding: HandleBinding,
        descriptor: LanguageDescriptor,
        method: str,
    ) -> str:
        identity = binding.identity
        if (
            binding.kind == ResourceKind.NETWORK
            and descriptor.url_grammar is CSHARP_URL_GRAMMAR
            and method != CSHARP_SEND_ASYNC
        ):
            target = target_arg_node(
                call_node,
                0,
                CSHARP_REQUEST_URI,
                keyword_arg_type=None,
                wrapper_type=descriptor.argument_wrapper_type,
            )
            constants = self.constants(call_node, CSHARP_URL_GRAMMAR, {})
            identity = url_target(target, CSHARP_URL_GRAMMAR, constants)
        return identity

    def _axios_request(
        self,
        node: Node,
        raw: str,
        import_map: dict[str, str],
    ) -> tuple[IODirection, str] | None:
        client, sep, verb = raw.partition(cs.SEPARATOR_DOT)
        if (
            not sep
            or not verb.islower()
            or verb.upper() not in HTTP_READ_VERBS | HTTP_WRITE_VERBS
        ):
            return None
        root = node
        while root.parent is not None:
            root = root.parent
        if self._axios_clients is None or self._axios_clients[0] != root:
            self._axios_clients = root, axios_clients(root, import_map)
        found = self._axios_clients[1].get(client)
        if not found:
            return None
        scope, base = found
        if not (scope.start_byte <= node.start_byte < scope.end_byte):
            return None
        constants = self.constants(node, JS_TS_URL_GRAMMAR, import_map)
        base = axios_request_base(node, verb, base)
        identity = client_url(
            target_arg_node(node, 0), base, JS_TS_URL_GRAMMAR, constants
        )
        direction = (
            IODirection.READ if verb.upper() in HTTP_READ_VERBS else IODirection.WRITE
        )
        return direction, identity

    def target_identity(
        self,
        node: Node,
        sink: IOSink | HandleConstructor,
        descriptor: LanguageDescriptor,
        import_map: Mapping[str, str],
    ) -> str:
        identity = self.network_identity(
            node,
            sink,
            descriptor.url_grammar,
            import_map,
            keyword_arg_type=descriptor.keyword_arg_type,
            wrapper_type=descriptor.argument_wrapper_type,
        )
        if identity is not None:
            return identity
        return literal_target(
            node, sink.target_arg, sink.target_kw, descriptor=descriptor
        )

    def network_identity(
        self,
        call_node: Node,
        sink: IOSink | HandleConstructor,
        grammar: UrlGrammar | None,
        import_map: Mapping[str, str],
        *,
        keyword_arg_type: str | None = cs.TS_PY_KEYWORD_ARGUMENT,
        wrapper_type: str | None = None,
    ) -> str | None:
        # A request URL built from a module constant or a `+` still names
        # the endpoint it calls (issue #2521). Only NETWORK targets fold:
        # they are what endpoint linking reads, and every other resource
        # kind keeps the identity shape its consumers already match on.
        if grammar is None or sink.kind is not ResourceKind.NETWORK:
            return None
        target = target_arg_node(
            call_node,
            sink.target_arg,
            sink.target_kw,
            keyword_arg_type=keyword_arg_type,
            wrapper_type=wrapper_type,
        )
        if target is None:
            return None
        return url_target(target, grammar, self.constants(target, grammar, import_map))

    def constants(
        self, node: Node, grammar: UrlGrammar, import_map: Mapping[str, str]
    ) -> Mapping[str, str]:
        root = node
        fields = grammar in (CSHARP_URL_GRAMMAR, JAVA_URL_GRAMMAR)
        while root.parent is not None:
            if fields and root.type == cs.TS_CLASS_DECLARATION:
                break
            root = root.parent
        cached = self._url_constants
        if cached is not None and cached[0].id == root.id:
            return cached[1]
        imported = imported_url_constants(
            import_map, self._module_paths, self._ast_cache, grammar
        )
        constants = module_url_constants(root, grammar, imported)
        self._url_constants = (root, constants)
        return constants
