//! What the I/O group's walks read of a JS/TS or a Python caller until phase
//! 5: with the `io` group on, Python's I/O access and flow walks still run on
//! each caller, but the callee of each call under it is the engine's
//! (docs/reports/PHASE4_JSTS.md and docs/reports/PHASE4_PYTHON.md, section 6).
//! Python finds a caller by its node's kind and span, and a call by its span.

/// Where a call lies: its first byte, and the one past its last.
pub type CallSpan = (usize, usize);
/// The definition a call reaches: its label and qualified name.
pub type Callee = (String, String);

/// One caller as the I/O group's walks take it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoCaller {
    /// The caller node's kind and byte span, by which Python finds it.
    pub kind: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub qualified_name: String,
    /// What the caller is: `Module` for the file itself.
    pub label: &'static str,
    /// What each call the flow walk may ask of reaches, None for one that
    /// reaches no definition, in source order.
    pub callees: Vec<(CallSpan, Option<Callee>)>,
}
