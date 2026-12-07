#pragma once

#include "server/json_utils.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ConversationStoreConfig {
    size_t max_conversations = 1024;
    size_t max_responses = 4096;
};

struct ConversationItem {
    std::string id;
    std::string type = "message";  // "message", "function_call", "function_call_output", "reasoning", "compaction"
    std::string role;              // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning;
    std::string name;
    std::string call_id;
    std::string arguments_json;
    JsonValue raw_item;            // Optional full OpenAI item JSON object
    JsonValue metadata = JsonValue::make_object();
    int64_t created_at = 0;
    int64_t updated_at = 0;
};

struct ItemPatch {
    std::optional<std::string> type;
    std::optional<std::string> role;
    std::optional<std::string> content;
    std::optional<std::string> reasoning;
    std::optional<std::string> name;
    std::optional<std::string> call_id;
    std::optional<std::string> arguments_json;
    std::optional<JsonValue> raw_item;
    std::optional<JsonValue> metadata;
    bool replace_metadata = false;
};

struct AddItemsOptions {
    std::optional<size_t> index;
    std::string after_item_id;
    std::string before_item_id;
};

struct ListItemsOptions {
    size_t limit = 100;
    std::string order = "asc";  // "asc" or "desc"
    std::string after;
    std::string before;
};

struct ListItemsResult {
    std::vector<ConversationItem> items;
    bool has_more = false;
    std::string first_id;
    std::string last_id;
};

struct Conversation {
    std::string id;
    JsonValue metadata = JsonValue::make_object();
    int64_t created_at = 0;
    int64_t updated_at = 0;
    std::vector<ConversationItem> items;
};

struct ListConversationsResult {
    std::vector<Conversation> conversations;
    bool has_more = false;
    std::string first_id;
    std::string last_id;
};

struct StoredResponse {
    std::string id;
    std::string model;
    std::string status = "completed";
    std::string previous_response_id;
    std::string conversation_id;
    std::string instructions;
    std::vector<ConversationItem> input_items;
    std::vector<ConversationItem> output_items;
    JsonValue response_json;
    JsonValue metadata = JsonValue::make_object();
    int64_t created_at = 0;
};

// Thread-safe, bounded-LRU in-memory store for OpenAI Conversations & Responses APIs.
class ConversationStore {
public:
    static constexpr size_t kMaxHistoryChainDepth = 256;

    explicit ConversationStore(ConversationStoreConfig cfg = {});

    // ---- Conversations CRUD & Item Manipulation ----
    Conversation create_conversation(JsonValue metadata = JsonValue::make_object(),
                                     std::vector<ConversationItem> initial_items = {},
                                     std::string explicit_id = "");

    std::optional<Conversation> get_conversation(const std::string& conv_id) const;

    ListConversationsResult list_conversations(size_t limit = 100,
                                               const std::string& order = "desc",
                                               const std::string& after = "",
                                               const std::string& before = "") const;

    std::optional<Conversation> update_conversation_metadata(const std::string& conv_id,
                                                             const JsonValue& metadata_patch,
                                                             bool replace = false);

    bool delete_conversation(const std::string& conv_id);

    bool list_items(const std::string& conv_id,
                    const ListItemsOptions& opts,
                    ListItemsResult& out,
                    std::string* err = nullptr) const;

    bool add_items(const std::string& conv_id,
                   std::vector<ConversationItem> items,
                   const AddItemsOptions& opts = {},
                   std::vector<ConversationItem>* out_added = nullptr,
                   std::string* err = nullptr);

    std::optional<ConversationItem> get_item(const std::string& conv_id,
                                             const std::string& item_id) const;

    bool update_item(const std::string& conv_id,
                     const std::string& item_id,
                     const ItemPatch& patch,
                     ConversationItem* out_updated = nullptr,
                     std::string* err = nullptr);

    bool delete_item(const std::string& conv_id,
                     const std::string& item_id,
                     std::string* err = nullptr);

    bool replace_items(const std::string& conv_id,
                       std::vector<ConversationItem> new_items,
                       std::string* err = nullptr);

    // ---- Stored Responses & previous_response_id Chain Resolution ----
    StoredResponse save_response(StoredResponse resp);

    std::optional<StoredResponse> get_response(const std::string& resp_id) const;

    bool delete_response(const std::string& resp_id);

    bool get_response_input_items(const std::string& resp_id,
                                  std::vector<ConversationItem>& out_items,
                                  std::string* err = nullptr) const;

    // Walks previous_response_id chain (with cycle & max-depth <= 256 protection)
    // and emits chronological history [oldest input/output ... newest input/output].
    bool resolve_history_chain(const std::string& previous_response_id,
                               std::vector<ConversationItem>& out_history,
                               std::string* err = nullptr,
                               size_t max_depth = kMaxHistoryChainDepth) const;

    std::optional<std::vector<ConversationItem>> resolve_history_chain(
        const std::string& previous_response_id,
        size_t max_depth = kMaxHistoryChainDepth) const;

    size_t conversation_count() const;
    size_t response_count() const;
    void clear();

private:
    std::string next_conv_id();
    std::string next_item_id();
    std::string next_resp_id();

    void touch_conv(std::list<Conversation>::iterator it) const;
    void touch_resp(std::list<StoredResponse>::iterator it) const;

    ConversationStoreConfig cfg_;
    mutable std::mutex mu_;
    mutable std::list<Conversation> conv_lru_;
    std::unordered_map<std::string, std::list<Conversation>::iterator> conv_index_;
    std::unordered_map<std::string, uint64_t> conv_order_;
    mutable std::list<StoredResponse> resp_lru_;
    std::unordered_map<std::string, std::list<StoredResponse>::iterator> resp_index_;

    std::atomic<uint64_t> conv_seq_{0};
    std::atomic<uint64_t> item_seq_{0};
    std::atomic<uint64_t> resp_seq_{0};
    uint64_t conv_order_seq_{0};
};

}  // namespace qwen4
