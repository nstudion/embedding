//! EmbeddingGemma 2 官方任務前綴（Task Steering / Asymmetric Retrieval）。
//!
//! EmbeddingGemma 2 屬於「非對稱檢索」模型：查詢句（query）與被索引文件（document）
//! 在向量化前**必須**加上對應的官方指示前綴，相似度表現才會準確：
//! - 寫入索引時：`title: {title|none} | text: {body}`（對應 [`TaskType::format_document`]）
//! - 檢索查詢時：`task: search result | query: {query}`（對應 [`TaskType::SearchQuery`]）
//!
//! 在 `nstudion-sre-agent`（ADR-0004）中：
//! - 記錄歷史故障 `incidents` 時送 `task = "document"`、`title = alertname`。
//! - 召回相似事件時送 `task = "search-query"`。

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// EmbeddingGemma 2 支援的官方任務前綴類型（CLI 與 JSON API 統一採 kebab-case）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize, Default)]
#[clap(rename_all = "kebab-case")]
#[serde(rename_all = "kebab-case")]
pub enum TaskType {
    /// 文件檢索用的查詢句（預設值）。
    #[default]
    SearchQuery,
    /// 要寫入向量庫的文件／段落（無標題版本；有標題請用 [`TaskType::format_document`]）。
    Document,
    /// 句子語意相似度比對（對稱比對任務）。
    SentenceSimilarity,
    /// 程式碼檢索查詢。
    CodeRetrieval,
    /// 問答檢索查詢。
    QuestionAnswering,
    /// 文字分類特徵提取。
    Classification,
    /// 文字分群特徵提取。
    Clustering,
    /// 原始文字不加任何任務前綴（例如已自行組好 `title: ... | text: ...` 時）。
    Raw,
}

impl TaskType {
    /// 解析 kebab-case 任務名稱字串（與 CLI / JSON API 完全一致），供 `http.rs` 回傳精確的 400 錯誤訊息。
    pub fn parse_kebab(s: &str) -> Result<Self, String> {
        match s {
            "search-query" => Ok(Self::SearchQuery),
            "document" => Ok(Self::Document),
            "sentence-similarity" => Ok(Self::SentenceSimilarity),
            "code-retrieval" => Ok(Self::CodeRetrieval),
            "question-answering" => Ok(Self::QuestionAnswering),
            "classification" => Ok(Self::Classification),
            "clustering" => Ok(Self::Clustering),
            "raw" => Ok(Self::Raw),
            _ => Err(format!(
                "invalid task {s:?}: expected one of search-query, document, sentence-similarity, \
                 code-retrieval, question-answering, classification, clustering, raw"
            )),
        }
    }

    /// 回傳 EmbeddingGemma 2 官方定義的 prompt 前綴字串。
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

    /// 將輸入文字前後空白修剪並拼接對應任務前綴（`Raw` 則原樣保留）。
    pub fn format_text(&self, text: &str) -> String {
        let prefix = self.prompt_prefix();
        if prefix.is_empty() {
            text.to_string()
        } else {
            format!("{}{}", prefix, text.trim())
        }
    }

    /// 以乾淨標題格式化文件：`title: {title|none} | text: {body}`。
    ///
    /// 注意：不可把 chunk ID 或檔案編號塞進 `title`，避免雜訊污染文件語意向量。
    pub fn format_document(title: Option<&str>, body: &str) -> String {
        let title_str = match title {
            Some(t) if !t.trim().is_empty() => t.trim(),
            _ => "none",
        };
        format!("title: {} | text: {}", title_str, body.trim())
    }
}
