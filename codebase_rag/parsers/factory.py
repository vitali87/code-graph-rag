from collections.abc import Mapping
from pathlib import Path

from ..capture import ALL_ENABLED, CaptureSelection
from ..constants import RelationshipType, SupportedLanguage
from ..services import IngestorProtocol
from ..types_defs import (
    ASTCacheProtocol,
    FunctionRegistryTrieProtocol,
    LanguageQueries,
    ModuleFilePaths,
    SimpleNameLookup,
)
from .call_processor import CallProcessor
from .definition_processor import DefinitionProcessor
from .import_processor import ImportProcessor
from .structure_processor import StructureProcessor
from .type_inference import TypeInferenceEngine


class ProcessorFactory:
    __slots__ = (
        "ingestor",
        "repo_path",
        "project_name",
        "queries",
        "function_registry",
        "simple_name_lookup",
        "ast_cache",
        "unignore_paths",
        "exclude_paths",
        "capture",
        "module_qn_to_file_path",
        "_import_processor",
        "_structure_processor",
        "_definition_processor",
        "_type_inference",
        "_call_processor",
        "_func_class_captures_cache",
    )

    def __init__(
        self,
        ingestor: IngestorProtocol,
        repo_path: Path,
        project_name: str,
        queries: Mapping[SupportedLanguage, LanguageQueries],
        function_registry: FunctionRegistryTrieProtocol,
        simple_name_lookup: SimpleNameLookup,
        ast_cache: ASTCacheProtocol,
        unignore_paths: frozenset[str] | None = None,
        exclude_paths: frozenset[str] | None = None,
        capture: CaptureSelection | None = None,
    ) -> None:
        self.ingestor = ingestor
        self.repo_path = repo_path
        self.project_name = project_name
        self.queries = queries
        self.function_registry = function_registry
        self.simple_name_lookup = simple_name_lookup
        self.ast_cache = ast_cache
        self.unignore_paths = unignore_paths
        self.exclude_paths = exclude_paths
        self.capture = capture if capture is not None else ALL_ENABLED

        self.module_qn_to_file_path: dict[str, Path] = ModuleFilePaths()
        self._func_class_captures_cache: dict[Path, dict] = {}

        self._import_processor: ImportProcessor | None = None
        self._structure_processor: StructureProcessor | None = None
        self._definition_processor: DefinitionProcessor | None = None
        self._type_inference: TypeInferenceEngine | None = None
        self._call_processor: CallProcessor | None = None

    def propagate_unignore_paths(
        self, resolved: frozenset[str] | None
    ) -> tuple[str, ...]:
        """Push a re-resolved unignore policy to every ALREADY-BUILT processor.

        Generated-source discovery re-resolves this policy per run, and every
        processor that prunes must prune identically or a sweep reads files the
        indexer skipped (issue #1088). That propagation used to be two named
        assignments at the call site, which is an inventory that fails open: a
        processor added later keeps a stale policy and nothing says so. The
        declaration tie-break (#1720) became the third consumer and was missed
        exactly that way (Greptile P1, PR #1728).

        So the consumers are DERIVED from ``__slots__`` rather than listed. A
        processor built later picks the policy up at construction, because it
        reads the value updated here.

        Returns the slots updated, so a caller can assert coverage rather than
        assume it.
        """
        self.unignore_paths = resolved
        updated: list[str] = []
        for slot in self.__slots__:
            if not slot.startswith("_"):
                continue
            built = getattr(self, slot, None)
            if built is None or not hasattr(built, "unignore_paths"):
                continue
            built.unignore_paths = resolved
            updated.append(slot)
        return tuple(updated)

    @property
    def import_processor(self) -> ImportProcessor:
        if self._import_processor is None:
            self._import_processor = ImportProcessor(
                repo_path=self.repo_path,
                project_name=self.project_name,
                ingestor=self.ingestor,
                function_registry=self.function_registry,
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
                module_qn_to_file_path=self.module_qn_to_file_path,
            )
        return self._import_processor

    @property
    def structure_processor(self) -> StructureProcessor:
        if self._structure_processor is None:
            self._structure_processor = StructureProcessor(
                ingestor=self.ingestor,
                repo_path=self.repo_path,
                project_name=self.project_name,
                queries=self.queries,
                unignore_paths=self.unignore_paths,
                exclude_paths=self.exclude_paths,
            )
        return self._structure_processor

    @property
    def definition_processor(self) -> DefinitionProcessor:
        if self._definition_processor is None:
            self._definition_processor = DefinitionProcessor(
                ingestor=self.ingestor,
                repo_path=self.repo_path,
                project_name=self.project_name,
                function_registry=self.function_registry,
                simple_name_lookup=self.simple_name_lookup,
                import_processor=self.import_processor,
                module_qn_to_file_path=self.module_qn_to_file_path,
                func_class_captures_cache=self._func_class_captures_cache,
                flow_capture_enabled=(
                    RelationshipType.FLOWS_TO in self.capture.enabled_rels
                ),
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
            )
        return self._definition_processor

    @property
    def type_inference(self) -> TypeInferenceEngine:
        if self._type_inference is None:
            self._type_inference = TypeInferenceEngine(
                import_processor=self.import_processor,
                function_registry=self.function_registry,
                repo_path=self.repo_path,
                project_name=self.project_name,
                ast_cache=self.ast_cache,
                queries=self.queries,
                module_qn_to_file_path=self.module_qn_to_file_path,
                class_inheritance=self.definition_processor.class_inheritance,
                simple_name_lookup=self.simple_name_lookup,
                class_field_types=self.definition_processor.class_field_types,
                class_field_guard_inner=self.definition_processor.class_field_guard_inner,
                class_field_element_types=self.definition_processor.class_field_element_types,
                rust_variant_payload_types=self.definition_processor.rust_variant_payload_types,
                class_owner_module=self.definition_processor.class_owner_module,
                rehydrated_definition_paths=(
                    self.definition_processor.rehydrated_definition_paths
                ),
                method_return_types=self.definition_processor.method_return_types,
                go_function_return_types=self.definition_processor.go_function_return_types,
                go_methods=self.definition_processor.go_methods,
                go_package_names=self.definition_processor.go_package_names,
                go_struct_embeds=self.definition_processor.go_struct_embeds,
                go_declaration_variants=(
                    self.definition_processor.go_declaration_variants
                ),
                go_call_sites=self.definition_processor.go_call_sites,
                python_call_sites=self.definition_processor.python_call_sites,
                python_external_sites=self.definition_processor.python_external_sites,
                go_external_sites=self.definition_processor.go_external_sites,
                java_call_sites=self.definition_processor.java_call_sites,
                java_external_sites=self.definition_processor.java_external_sites,
                csharp_partial_groups=self.definition_processor.csharp_partial_groups,
                csharp_extension_methods=self.definition_processor.csharp_extension_methods,
                csharp_call_sites=self.definition_processor.csharp_call_sites,
                csharp_arg_flows=self.definition_processor.csharp_arg_flows,
                csharp_bind_flows=self.definition_processor.csharp_bind_flows,
                csharp_out_writes=self.definition_processor.csharp_out_writes,
                csharp_external_sites=self.definition_processor.csharp_external_sites,
                csharp_local_functions=self.definition_processor.csharp_local_functions,
                csharp_generic_methods=self.definition_processor.csharp_generic_methods,
                csharp_call_shapes=self.definition_processor.csharp_call_shapes,
                csharp_class_generic_arity=self.definition_processor.csharp_class_generic_arity,
                csharp_class_owner_module=self.definition_processor.csharp_class_owner_module,
                csharp_class_namespaced=self.definition_processor.csharp_class_namespaced,
                csharp_namespaced_qns=self.definition_processor.csharp_namespaced_qns,
                csharp_method_return_types=self.definition_processor.csharp_method_return_types,
                csharp_generic_shapes=self.definition_processor.csharp_generic_shapes,
                csharp_implicit_conversions=self.definition_processor.csharp_implicit_conversions,
                function_locations=self.definition_processor.function_locations,
                dart_extends_type_args=self.definition_processor.dart_extends_type_args,
                dart_constructor_qns=self.definition_processor.dart_constructor_qns,
                dart_extension_on_types=self.definition_processor.dart_extension_on_types,
            )
        return self._type_inference

    @property
    def call_processor(self) -> CallProcessor:
        if self._call_processor is None:
            self._call_processor = CallProcessor(
                ingestor=self.ingestor,
                repo_path=self.repo_path,
                project_name=self.project_name,
                function_registry=self.function_registry,
                import_processor=self.import_processor,
                type_inference=self.type_inference,
                class_inheritance=self.definition_processor.class_inheritance,
                type_aliases=self.definition_processor.type_aliases,
                interface_implementers=self.definition_processor.interface_implementers,
                capture=self.capture,
                module_qn_to_file_path=self.module_qn_to_file_path,
                cpp_out_of_class_methods=self.definition_processor.cpp_out_of_class_methods,
                function_locations=self.definition_processor.function_locations,
                macro_qns=self.definition_processor.macro_qns,
                cpp_callable_fields=self.definition_processor.cpp_callable_fields,
                ast_cache=self.ast_cache,
                go_package_names=self.definition_processor.go_package_names,
                sql_sources=self.definition_processor.sql_sources,
                rehydrated_definition_paths=(
                    self.definition_processor.rehydrated_definition_paths
                ),
                rust_function_modules=(self.definition_processor.rust_function_modules),
                declared_module_qns=self.definition_processor.declared_module_qns,
                rehydrated_interface_implementers=(
                    self.definition_processor.rehydrated_interface_implementers
                ),
                go_links=self.definition_processor.go_link_state(),
            )
        return self._call_processor
