//! Core shared types, provenance tags, and error definitions for Project Genesis.

use std::fmt;

/// Provenance status for every stored claim, chunk, or hypothesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provenance {
    ExtractedFromBook,
    UserStated,
    LocalToolVerified,
    UnverifiedHypothesis,
    Contradicted,
}

impl Provenance {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExtractedFromBook => "EXTRACTED_FROM_BOOK",
            Self::UserStated => "USER_STATED",
            Self::LocalToolVerified => "LOCAL_TOOL_VERIFIED",
            Self::UnverifiedHypothesis => "UNVERIFIED_HYPOTHESIS",
            Self::Contradicted => "CONTRADICTED",
        }
    }
}

impl fmt::Display for Provenance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Core error type for Project Genesis crates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenesisError {
    InvalidInput(String),
    SecurityViolation(String),
    MalformedDocument(String),
    UnsupportedFormat(String),
    Storage(String),
    NotFound(String),
}

impl fmt::Display for GenesisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::SecurityViolation(msg) => write!(f, "security violation: {msg}"),
            Self::MalformedDocument(msg) => write!(f, "malformed document: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported format: {msg}"),
            Self::Storage(msg) => write!(f, "storage error: {msg}"),
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
        }
    }
}

impl std::error::Error for GenesisError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_strings_match_python_schema() {
        assert_eq!(
            Provenance::ExtractedFromBook.as_str(),
            "EXTRACTED_FROM_BOOK"
        );
        assert_eq!(Provenance::UserStated.as_str(), "USER_STATED");
        assert_eq!(
            Provenance::LocalToolVerified.as_str(),
            "LOCAL_TOOL_VERIFIED"
        );
        assert_eq!(
            Provenance::UnverifiedHypothesis.as_str(),
            "UNVERIFIED_HYPOTHESIS"
        );
        assert_eq!(Provenance::Contradicted.as_str(), "CONTRADICTED");
    }
}
