//! What the read asks the interpreter that runs cgr (`Interpreter`), over
//! PyO3. A worker takes the interpreter lock for one question, while the
//! caller waits with it released.

use std::sync::{Mutex, PoisonError};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

use super::literal::Names;
use super::{Interpreter, Test};

/// The interpreter's answers, the texts by the reader Python hands over.
pub struct Running {
    /// `(path from the root, bytes) -> UTF-8 bytes`.
    decode: Py<PyAny>,
    /// The first error it raised.
    raised: Mutex<Option<PyErr>>,
}

impl Running {
    pub fn new(decode: Py<PyAny>) -> Self {
        Running {
            decode,
            raised: Mutex::new(None),
        }
    }

    /// The error a question ended in, for the caller to raise.
    pub fn raised(self) -> PyResult<()> {
        let raised = self.raised.into_inner();
        raised
            .unwrap_or_else(PoisonError::into_inner)
            .map_or(Ok(()), Err)
    }
}

impl Interpreter for Running {
    fn decoded(&self, path: &str, source: &[u8]) -> Option<Vec<u8>> {
        let text = Python::attach(|py| {
            self.decode
                .bind(py)
                .call1((path, PyBytes::new(py, source)))?
                .extract::<Vec<u8>>()
        });
        text.map_err(|error| {
            let mut raised = self.raised.lock().unwrap_or_else(PoisonError::into_inner);
            raised.get_or_insert(error);
        })
        .ok()
    }

    fn holds(&self, test: Test, text: &str) -> bool {
        holds(test, text)
    }
}

/// What the interpreter says by `test` of `text`.
pub fn holds(test: Test, text: &str) -> bool {
    let method = match test {
        Test::Alphanumeric => "isalnum",
        Test::Decimal => "isdecimal",
        Test::Identifier => "isidentifier",
    };
    Python::attach(|py| {
        let answer = PyString::new(py, text).call_method0(method);
        answer.is_ok_and(|answer| answer.is_truthy().unwrap_or_default())
    })
}

impl Names for Running {
    fn character(&self, name: &str) -> Option<char> {
        Python::attach(|py| {
            let table = py.import("unicodedata").ok()?;
            // A name of several characters is none a string can spell.
            table.call_method1("lookup", (name,)).ok()?.extract().ok()
        })
    }
}
