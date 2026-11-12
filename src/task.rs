use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Task types supported by EmbeddingGemma 2 with instruction prefixes
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize, Default)]
#[clap(rename_all = "kebab-case")]
pub enum TaskType {
    /// Query for document retrieval / search
    #[default]
    SearchQuery,
    /// Document / passage to be indexed
    Document,
    /// Semantic textual similarity / sentence similarity
    SentenceSimilarity,
    /// Code retrieval / programming question search
    CodeRetrieval,
    /// Question answering
    QuestionAnswering,
    /// Classification / text categorization
    Classification,
    /// Clustering
    Clustering,
    /// Raw text without any task instruction prefix
    Raw,
}

impl TaskType {
    /// Returns the official prompt prefix defined by EmbeddingGemma 2
    pub fn prompt_prefix(&self) -> &'static str {
        match self {
            TaskType::SearchQuery => "task: search result | query: ",
            TaskType::Document => "title: none | text: ",
            TaskType::SentenceSimilarity => "task: sentence similarity | query: ",
            TaskType::CodeRetrieval => "task: code retrieval | query: ",
            TaskType::QuestionAnswering => "task: question answering | query: ",
            TaskType::Classification => "task: classification | query: ",
            TaskType::Clustering => "task: clustering | query: ",
            TaskType::Raw => "",
        }
    }

    /// Formats the input text with the appropriate task prompt
    pub fn format_text(&self, text: &str) -> String {
        let prefix = self.prompt_prefix();
        if prefix.is_empty() {
            text.to_string()
        } else {
            format!("{}{}", prefix, text.trim())
        }
    }

    /// Formats a document with an optional clean title (not polluted with chunk IDs)
    pub fn format_document(title: Option<&str>, body: &str) -> String {
        let title_str = match title {
            Some(t) if !t.trim().is_empty() => t.trim(),
            _ => "none",
        };
        format!("title: {} | text: {}", title_str, body.trim())
    }
}
