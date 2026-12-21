from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class TextDocuments(_message.Message):
    __slots__ = ("documents",)
    DOCUMENTS_FIELD_NUMBER: _ClassVar[int]
    documents: _containers.RepeatedCompositeFieldContainer[TextDocument]
    def __init__(self, documents: _Optional[_Iterable[_Union[TextDocument, _Mapping]]] = ...) -> None: ...

class TextDocument(_message.Message):
    __slots__ = ("schema", "uri", "text", "symbols", "occurrences", "language", "md5", "synthetics")
    SCHEMA_FIELD_NUMBER: _ClassVar[int]
    URI_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    SYMBOLS_FIELD_NUMBER: _ClassVar[int]
    OCCURRENCES_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    MD5_FIELD_NUMBER: _ClassVar[int]
    SYNTHETICS_FIELD_NUMBER: _ClassVar[int]
    schema: int
    uri: str
    text: str
    symbols: _containers.RepeatedCompositeFieldContainer[SymbolInformation]
    occurrences: _containers.RepeatedCompositeFieldContainer[SymbolOccurrence]
    language: int
    md5: str
    synthetics: _containers.RepeatedCompositeFieldContainer[Synthetic]
    def __init__(self, schema: _Optional[int] = ..., uri: _Optional[str] = ..., text: _Optional[str] = ..., symbols: _Optional[_Iterable[_Union[SymbolInformation, _Mapping]]] = ..., occurrences: _Optional[_Iterable[_Union[SymbolOccurrence, _Mapping]]] = ..., language: _Optional[int] = ..., md5: _Optional[str] = ..., synthetics: _Optional[_Iterable[_Union[Synthetic, _Mapping]]] = ...) -> None: ...

class Range(_message.Message):
    __slots__ = ("start_line", "start_character", "end_line", "end_character")
    START_LINE_FIELD_NUMBER: _ClassVar[int]
    START_CHARACTER_FIELD_NUMBER: _ClassVar[int]
    END_LINE_FIELD_NUMBER: _ClassVar[int]
    END_CHARACTER_FIELD_NUMBER: _ClassVar[int]
    start_line: int
    start_character: int
    end_line: int
    end_character: int
    def __init__(self, start_line: _Optional[int] = ..., start_character: _Optional[int] = ..., end_line: _Optional[int] = ..., end_character: _Optional[int] = ...) -> None: ...

class SymbolOccurrence(_message.Message):
    __slots__ = ("range", "symbol", "role")
    class Role(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        UNKNOWN_ROLE: _ClassVar[SymbolOccurrence.Role]
        REFERENCE: _ClassVar[SymbolOccurrence.Role]
        DEFINITION: _ClassVar[SymbolOccurrence.Role]
    UNKNOWN_ROLE: SymbolOccurrence.Role
    REFERENCE: SymbolOccurrence.Role
    DEFINITION: SymbolOccurrence.Role
    RANGE_FIELD_NUMBER: _ClassVar[int]
    SYMBOL_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    range: Range
    symbol: str
    role: SymbolOccurrence.Role
    def __init__(self, range: _Optional[_Union[Range, _Mapping]] = ..., symbol: _Optional[str] = ..., role: _Optional[_Union[SymbolOccurrence.Role, str]] = ...) -> None: ...

class SymbolInformation(_message.Message):
    __slots__ = ("symbol", "kind", "display_name", "signature")
    class Kind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        UNKNOWN_KIND: _ClassVar[SymbolInformation.Kind]
        METHOD: _ClassVar[SymbolInformation.Kind]
        MACRO: _ClassVar[SymbolInformation.Kind]
        OBJECT: _ClassVar[SymbolInformation.Kind]
        CLASS: _ClassVar[SymbolInformation.Kind]
        TRAIT: _ClassVar[SymbolInformation.Kind]
        INTERFACE: _ClassVar[SymbolInformation.Kind]
    UNKNOWN_KIND: SymbolInformation.Kind
    METHOD: SymbolInformation.Kind
    MACRO: SymbolInformation.Kind
    OBJECT: SymbolInformation.Kind
    CLASS: SymbolInformation.Kind
    TRAIT: SymbolInformation.Kind
    INTERFACE: SymbolInformation.Kind
    SYMBOL_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    symbol: str
    kind: SymbolInformation.Kind
    display_name: str
    signature: Signature
    def __init__(self, symbol: _Optional[str] = ..., kind: _Optional[_Union[SymbolInformation.Kind, str]] = ..., display_name: _Optional[str] = ..., signature: _Optional[_Union[Signature, _Mapping]] = ...) -> None: ...

class Signature(_message.Message):
    __slots__ = ("class_signature", "method_signature", "value_signature", "extended_method_signature")
    CLASS_SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    METHOD_SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    VALUE_SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    EXTENDED_METHOD_SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    class_signature: ClassSignature
    method_signature: MethodSignature
    value_signature: ValueSignature
    extended_method_signature: ExtendedMethodSignature
    def __init__(self, class_signature: _Optional[_Union[ClassSignature, _Mapping]] = ..., method_signature: _Optional[_Union[MethodSignature, _Mapping]] = ..., value_signature: _Optional[_Union[ValueSignature, _Mapping]] = ..., extended_method_signature: _Optional[_Union[ExtendedMethodSignature, _Mapping]] = ...) -> None: ...

class ClassSignature(_message.Message):
    __slots__ = ("declarations",)
    DECLARATIONS_FIELD_NUMBER: _ClassVar[int]
    declarations: Scope
    def __init__(self, declarations: _Optional[_Union[Scope, _Mapping]] = ...) -> None: ...

class Scope(_message.Message):
    __slots__ = ("symlinks",)
    SYMLINKS_FIELD_NUMBER: _ClassVar[int]
    symlinks: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, symlinks: _Optional[_Iterable[str]] = ...) -> None: ...

class MethodSignature(_message.Message):
    __slots__ = ("return_type",)
    RETURN_TYPE_FIELD_NUMBER: _ClassVar[int]
    return_type: Type
    def __init__(self, return_type: _Optional[_Union[Type, _Mapping]] = ...) -> None: ...

class ExtendedMethodSignature(_message.Message):
    __slots__ = ("return_type",)
    RETURN_TYPE_FIELD_NUMBER: _ClassVar[int]
    return_type: Type
    def __init__(self, return_type: _Optional[_Union[Type, _Mapping]] = ...) -> None: ...

class ValueSignature(_message.Message):
    __slots__ = ("tpe",)
    TPE_FIELD_NUMBER: _ClassVar[int]
    tpe: Type
    def __init__(self, tpe: _Optional[_Union[Type, _Mapping]] = ...) -> None: ...

class Type(_message.Message):
    __slots__ = ("type_ref", "single_type", "this_type")
    TYPE_REF_FIELD_NUMBER: _ClassVar[int]
    SINGLE_TYPE_FIELD_NUMBER: _ClassVar[int]
    THIS_TYPE_FIELD_NUMBER: _ClassVar[int]
    type_ref: TypeRef
    single_type: TypeRef
    this_type: IdTree
    def __init__(self, type_ref: _Optional[_Union[TypeRef, _Mapping]] = ..., single_type: _Optional[_Union[TypeRef, _Mapping]] = ..., this_type: _Optional[_Union[IdTree, _Mapping]] = ...) -> None: ...

class TypeRef(_message.Message):
    __slots__ = ("symbol",)
    SYMBOL_FIELD_NUMBER: _ClassVar[int]
    symbol: str
    def __init__(self, symbol: _Optional[str] = ...) -> None: ...

class Synthetic(_message.Message):
    __slots__ = ("range", "tree")
    RANGE_FIELD_NUMBER: _ClassVar[int]
    TREE_FIELD_NUMBER: _ClassVar[int]
    range: Range
    tree: Tree
    def __init__(self, range: _Optional[_Union[Range, _Mapping]] = ..., tree: _Optional[_Union[Tree, _Mapping]] = ...) -> None: ...

class Tree(_message.Message):
    __slots__ = ("apply_tree", "function_tree", "id_tree", "select_tree", "type_apply_tree")
    APPLY_TREE_FIELD_NUMBER: _ClassVar[int]
    FUNCTION_TREE_FIELD_NUMBER: _ClassVar[int]
    ID_TREE_FIELD_NUMBER: _ClassVar[int]
    SELECT_TREE_FIELD_NUMBER: _ClassVar[int]
    TYPE_APPLY_TREE_FIELD_NUMBER: _ClassVar[int]
    apply_tree: ApplyTree
    function_tree: FunctionTree
    id_tree: IdTree
    select_tree: SelectTree
    type_apply_tree: TypeApplyTree
    def __init__(self, apply_tree: _Optional[_Union[ApplyTree, _Mapping]] = ..., function_tree: _Optional[_Union[FunctionTree, _Mapping]] = ..., id_tree: _Optional[_Union[IdTree, _Mapping]] = ..., select_tree: _Optional[_Union[SelectTree, _Mapping]] = ..., type_apply_tree: _Optional[_Union[TypeApplyTree, _Mapping]] = ...) -> None: ...

class ApplyTree(_message.Message):
    __slots__ = ("function", "arguments")
    FUNCTION_FIELD_NUMBER: _ClassVar[int]
    ARGUMENTS_FIELD_NUMBER: _ClassVar[int]
    function: Tree
    arguments: _containers.RepeatedCompositeFieldContainer[Tree]
    def __init__(self, function: _Optional[_Union[Tree, _Mapping]] = ..., arguments: _Optional[_Iterable[_Union[Tree, _Mapping]]] = ...) -> None: ...

class FunctionTree(_message.Message):
    __slots__ = ("body",)
    BODY_FIELD_NUMBER: _ClassVar[int]
    body: Tree
    def __init__(self, body: _Optional[_Union[Tree, _Mapping]] = ...) -> None: ...

class IdTree(_message.Message):
    __slots__ = ("symbol",)
    SYMBOL_FIELD_NUMBER: _ClassVar[int]
    symbol: str
    def __init__(self, symbol: _Optional[str] = ...) -> None: ...

class SelectTree(_message.Message):
    __slots__ = ("qualifier", "id")
    QUALIFIER_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    qualifier: Tree
    id: IdTree
    def __init__(self, qualifier: _Optional[_Union[Tree, _Mapping]] = ..., id: _Optional[_Union[IdTree, _Mapping]] = ...) -> None: ...

class TypeApplyTree(_message.Message):
    __slots__ = ("function",)
    FUNCTION_FIELD_NUMBER: _ClassVar[int]
    function: Tree
    def __init__(self, function: _Optional[_Union[Tree, _Mapping]] = ...) -> None: ...
