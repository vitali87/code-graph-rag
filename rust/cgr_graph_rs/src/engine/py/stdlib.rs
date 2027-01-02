//! What the graph says of Python's standard library: the classes of the table
//! both engines read (`codebase_rag/parsers/py_stdlib.txt`, which
//! `codebase_rag/parsers/py_stdlib.py` reads for Python).

use std::collections::{HashMap, HashSet};

/// Between a line's fields (`cs.PY_STDLIB_FIELD_SEPARATOR`).
const FIELD_SEPARATOR: char = '\t';
/// What a class's line, and that of another path of one, start with
/// (`cs.PyStdlibLine`).
const CLASS: &str = "class";
const ALIAS: &str = "alias";
/// What may stand before a builtin's name (`cs.PY_BUILTINS_PREFIX`).
const BUILTINS: &str = "builtins.";

/// A class as its line says it: its bases and the names its body binds, each
/// list parted by blanks.
#[derive(Debug, Clone, Copy)]
struct Class<'t> {
    bases: &'t str,
    names: &'t str,
}

/// The table's classes, by the path each is defined at.
#[derive(Debug, Default)]
pub struct Library<'t> {
    classes: HashMap<&'t str, Class<'t>>,
    /// The other paths a class is imported by.
    aliases: HashMap<&'t str, &'t str>,
}

impl<'t> Library<'t> {
    pub fn read(table: &'t str) -> Self {
        let mut library = Library::default();
        for line in table.lines() {
            let fields: Vec<&str> = line.split(FIELD_SEPARATOR).collect();
            match fields[..] {
                [CLASS, name, bases, names] => {
                    library.classes.insert(name, Class { bases, names });
                }
                [ALIAS, path, name] => {
                    library.aliases.insert(path, name);
                }
                _ => {}
            }
        }
        library
    }

    /// Where the class that `path` imports is defined.
    fn defined_at<'p>(&'p self, path: &'p str) -> &'p str {
        let path = path.strip_prefix(BUILTINS).unwrap_or(path);
        self.aliases.get(path).copied().unwrap_or(path)
    }

    /// `external_class_may_bind`: whether a class outside the project may have
    /// a member `name`: one the table does not hold may have any.
    pub fn may_bind(&self, path: &str, name: &str) -> bool {
        !self.classes.contains_key(self.defined_at(path)) || self.members(path).contains(name)
    }

    /// Every name the class has, its bases' too, by a path it is imported by
    /// (`stdlib_class_members`); none for a class the table does not hold.
    pub fn members(&self, path: &str) -> HashSet<&'t str> {
        let name = self.defined_at(path);
        let mut members = HashSet::new();
        let mut seen = HashSet::from([name]);
        let mut pending = vec![name];
        while let Some(class) = pending.pop().and_then(|name| self.classes.get(name)) {
            members.extend(class.names.split_whitespace());
            pending.extend(
                class
                    .bases
                    .split_whitespace()
                    .filter(|base| seen.insert(base)),
            );
        }
        members
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = "# A comment.\n\
        releases\t3.12.13\n\
        class\tobject\t\t__init__ __repr__\n\
        class\tcmd.Cmd\tobject\tcmdloop precmd\n\
        class\tpdb.Pdb\tcmd.Cmd bdb.Bdb\tset_trace\n\
        class\tbdb.Bdb\tobject\treset\n\
        alias\tdebug.Pdb\tpdb.Pdb\n";

    fn members(path: &str) -> Vec<&'static str> {
        let mut members: Vec<&str> = Library::read(TABLE).members(path).into_iter().collect();
        members.sort_unstable();
        members
    }

    #[test]
    fn a_class_has_its_bases_names_by_each_of_its_paths() {
        let every = [
            "__init__",
            "__repr__",
            "cmdloop",
            "precmd",
            "reset",
            "set_trace",
        ];

        assert_eq!(members("pdb.Pdb"), every);
        assert_eq!(members("debug.Pdb"), every);
    }

    #[test]
    fn a_builtin_is_found_with_its_module_s_name_too() {
        assert_eq!(members("builtins.object"), ["__init__", "__repr__"]);
        assert_eq!(members("object"), ["__init__", "__repr__"]);
    }

    #[test]
    fn a_class_the_table_does_not_hold_has_no_names() {
        assert!(members("pdb").is_empty());
        assert!(members("pkg.Pdb").is_empty());
    }
}
