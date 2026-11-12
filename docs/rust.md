# Rust 程式語言與記憶體安全

Rust 是一門系統程式語言，其核心特色是在不使用垃圾回收機制（Garbage Collection）的情況下，保證記憶體安全與執行緒安全。
Rust 透過所有權（Ownership）、借用（Borrowing）以及生命週期（Lifetimes）的編譯期檢查機制，避免了懸垂指標（Dangling Pointers）、雙重釋放（Double Free）以及資料競爭（Data Races）。
