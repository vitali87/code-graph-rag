//! What the callable flow's finalize (`engine::callable_flow`) asks of a run's
//! Go definitions.

use super::resolve::Resolution;
use super::view::View;
use super::walk::{add_resolution, INSTANTIATES};
use super::Row;
use crate::engine::callable_flow::{Definitions, SiteProperties};
use crate::engine::merge::Label;

impl Definitions for View<'_> {
    type Verdict = Resolution;

    fn label_of(&self, qualified_name: &str) -> Option<Label> {
        self.label(qualified_name)
    }

    fn variants_of(&self, qualified_name: &str) -> Vec<String> {
        self.variants(qualified_name)
    }

    fn invoked_parameters(&self, qualified_name: &str) -> &[(String, usize)] {
        let invoked = self.index.go.callable_params.get(qualified_name);
        invoked.map_or(&[], Vec::as_slice)
    }

    /// Only into a receiver this pass walked: the index knows every Go
    /// function's callable parameters, but where one invokes them only its
    /// file's walk tells. A receiver whose file the run left alone keeps the
    /// edges its own last walk wrote, at their sites, as with Go on Python,
    /// whose registry holds the callable parameters of the files it parsed
    /// alone; a siteless edge would stand beside them.
    fn keeps_unwalked(&self, _: &str) -> bool {
        false
    }

    fn row(
        &self,
        (start_label, start): (&'static str, &str),
        rel_type: &'static str,
        (end_label, end): (Label, &str),
        site: SiteProperties,
        verdict: Option<&Resolution>,
    ) -> Row {
        let mut properties = site;
        add_resolution(
            &mut properties,
            verdict.copied().unwrap_or(Resolution::Exact),
        );
        let rel_type = if end_label == Label::Class {
            INSTANTIATES
        } else {
            rel_type
        };
        Row {
            start: (start_label, start.to_owned()),
            rel_type,
            end: (end_label.name(), end.to_owned()),
            properties,
        }
    }
}
