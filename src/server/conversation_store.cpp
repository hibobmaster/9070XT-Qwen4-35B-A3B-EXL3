#include "server/conversation_store.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <unordered_set>

namespace qwen4 {

namespace {

int64_t unix_now() noexcept {
    return static_cast<int64_t>(std::time(nullptr));
}

void apply_metadata_patch(JsonValue& target, const JsonValue& patch, bool replace) {
    if (replace) {
        target = patch.is_object() ? patch : JsonValue::make_object();
        return;
    }
    if (!target.is_object()) {
        target = JsonValue::make_object();
    }
    if (!patch.is_object()) {
        return;
    }
    for (const auto& [k, v] : patch.as_object()) {
        if (v.is_null()) {
            target.erase(k);
        } else {
            target.set(k, v);
        }
    }
}

template <typename T, typename GetIdFn>
void apply_cursor_pagination(std::vector<T>& ordered,
                             size_t limit,
                             const std::string& after,
                             const std::string& before,
                             GetIdFn get_id,
                             bool& out_has_more,
                             std::string& out_first_id,
                             std::string& out_last_id) {
    out_has_more = false;
    out_first_id.clear();
    out_last_id.clear();

    if (!after.empty()) {
        size_t pos = ordered.size();
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (get_id(ordered[i]) == after) {
                pos = i;
                break;
            }
        }
        if (pos == ordered.size()) {
            ordered.clear();
            return;
        }
        ordered.erase(ordered.begin(), ordered.begin() + static_cast<std::ptrdiff_t>(pos + 1));
    }

    if (!before.empty()) {
        size_t pos = ordered.size();
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (get_id(ordered[i]) == before) {
                pos = i;
                break;
            }
        }
        if (pos == ordered.size()) {
            ordered.clear();
            return;
        }
        ordered.erase(ordered.begin() + static_cast<std::ptrdiff_t>(pos), ordered.end());
    }

    if (ordered.size() > limit) {
        out_has_more = true;
        ordered.resize(limit);
    }

    if (!ordered.empty()) {
        out_first_id = get_id(ordered.front());
        out_last_id = get_id(ordered.back());
    }
}

}  // namespace

ConversationStore::ConversationStore(ConversationStoreConfig cfg) : cfg_(cfg) {
    if (cfg_.max_conversations == 0) cfg_.max_conversations = 1;
    if (cfg_.max_responses == 0) cfg_.max_responses = 1;
}

std::string ConversationStore::next_conv_id() {
    uint64_t seq = conv_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "conv_%016llx", static_cast<unsigned long long>(seq));
    return std::string(buf);
}

std::string ConversationStore::next_item_id() {
    uint64_t seq = item_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "item_%016llx", static_cast<unsigned long long>(seq));
    return std::string(buf);
}

std::string ConversationStore::next_resp_id() {
    uint64_t seq = resp_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "resp_%016llx", static_cast<unsigned long long>(seq));
    return std::string(buf);
}

void ConversationStore::touch_conv(std::list<Conversation>::iterator it) const {
    if (it != conv_lru_.begin()) {
        conv_lru_.splice(conv_lru_.begin(), conv_lru_, it);
    }
}

void ConversationStore::touch_resp(std::list<StoredResponse>::iterator it) const {
    if (it != resp_lru_.begin()) {
        resp_lru_.splice(resp_lru_.begin(), resp_lru_, it);
    }
}

Conversation ConversationStore::create_conversation(JsonValue metadata,
                                                    std::vector<ConversationItem> initial_items,
                                                    std::string explicit_id) {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t now = unix_now();

    std::string id = explicit_id.empty() ? next_conv_id() : std::move(explicit_id);
    auto existing_it = conv_index_.find(id);
    if (existing_it != conv_index_.end()) {
        id = next_conv_id();
    }

    if (conv_lru_.size() >= cfg_.max_conversations && !conv_lru_.empty()) {
        conv_order_.erase(conv_lru_.back().id);
        conv_index_.erase(conv_lru_.back().id);
        conv_lru_.pop_back();
    }

    Conversation conv;
    conv.id = id;
    conv.metadata = metadata.is_object() ? std::move(metadata) : JsonValue::make_object();
    conv.created_at = now;
    conv.updated_at = now;

    std::unordered_set<std::string> seen_ids;
    conv.items.reserve(initial_items.size());
    for (auto& item : initial_items) {
        if (item.id.empty() || seen_ids.count(item.id)) {
            item.id = next_item_id();
        }
        seen_ids.insert(item.id);
        if (item.type.empty()) item.type = "message";
        if (!item.metadata.is_object()) item.metadata = JsonValue::make_object();
        if (item.created_at == 0) item.created_at = now;
        if (item.updated_at == 0) item.updated_at = item.created_at;
        conv.items.push_back(std::move(item));
    }

    conv_lru_.push_front(std::move(conv));
    conv_index_[id] = conv_lru_.begin();
    conv_order_[id] = ++conv_order_seq_;
    return conv_lru_.front();
}

std::optional<Conversation> ConversationStore::get_conversation(const std::string& conv_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) return std::nullopt;
    touch_conv(it->second);
    return *it->second;
}

ListConversationsResult ConversationStore::list_conversations(size_t limit,
                                                              const std::string& order,
                                                              const std::string& after,
                                                              const std::string& before) const {
    std::lock_guard<std::mutex> lk(mu_);
    ListConversationsResult res;

    std::vector<Conversation> ordered;
    ordered.reserve(conv_lru_.size());
    for (const auto& c : conv_lru_) {
        ordered.push_back(c);
    }

    const bool asc = (order == "asc");
    std::sort(ordered.begin(), ordered.end(), [&](const Conversation& a, const Conversation& b) {
        auto oit_a = conv_order_.find(a.id);
        auto oit_b = conv_order_.find(b.id);
        uint64_t oa = (oit_a != conv_order_.end()) ? oit_a->second : 0;
        uint64_t ob = (oit_b != conv_order_.end()) ? oit_b->second : 0;
        return asc ? (oa < ob) : (oa > ob);
    });

    apply_cursor_pagination(
        ordered, limit, after, before,
        [](const Conversation& c) -> const std::string& { return c.id; },
        res.has_more, res.first_id, res.last_id);
    res.conversations = std::move(ordered);
    return res;
}

std::optional<Conversation> ConversationStore::update_conversation_metadata(
    const std::string& conv_id,
    const JsonValue& metadata_patch,
    bool replace)
{
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) return std::nullopt;
    touch_conv(it->second);
    apply_metadata_patch(it->second->metadata, metadata_patch, replace);
    it->second->updated_at = unix_now();
    return *it->second;
}

bool ConversationStore::delete_conversation(const std::string& conv_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) return false;
    conv_lru_.erase(it->second);
    conv_order_.erase(conv_id);
    conv_index_.erase(it);
    return true;
}

bool ConversationStore::list_items(const std::string& conv_id,
                                   const ListItemsOptions& opts,
                                   ListItemsResult& out,
                                   std::string* err) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) {
        if (err) *err = "conversation not found: " + conv_id;
        return false;
    }
    touch_conv(it->second);

    const auto& src = it->second->items;
    std::vector<ConversationItem> ordered;
    ordered.reserve(src.size());
    if (opts.order == "desc") {
        for (auto rit = src.rbegin(); rit != src.rend(); ++rit) {
            ordered.push_back(*rit);
        }
    } else {
        ordered.assign(src.begin(), src.end());
    }

    apply_cursor_pagination(
        ordered, opts.limit, opts.after, opts.before,
        [](const ConversationItem& item) -> const std::string& { return item.id; },
        out.has_more, out.first_id, out.last_id);
    out.items = std::move(ordered);
    return true;
}

bool ConversationStore::add_items(const std::string& conv_id,
                                  std::vector<ConversationItem> items,
                                  const AddItemsOptions& opts,
                                  std::vector<ConversationItem>* out_added,
                                  std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) {
        if (err) *err = "conversation not found: " + conv_id;
        return false;
    }

    const int pos_spec_count =
        (opts.index.has_value() ? 1 : 0) +
        (!opts.after_item_id.empty() ? 1 : 0) +
        (!opts.before_item_id.empty() ? 1 : 0);
    if (pos_spec_count > 1) {
        if (err) *err = "specify at most one of index, after_item_id, or before_item_id";
        return false;
    }

    auto& vec = it->second->items;
    auto insert_it = vec.end();

    if (opts.index.has_value()) {
        if (*opts.index > vec.size()) {
            if (err) *err = "insert index out of range";
            return false;
        }
        insert_it = vec.begin() + static_cast<std::ptrdiff_t>(*opts.index);
    } else if (!opts.after_item_id.empty()) {
        auto target = std::find_if(vec.begin(), vec.end(), [&](const ConversationItem& item) {
            return item.id == opts.after_item_id;
        });
        if (target == vec.end()) {
            if (err) *err = "after_item_id not found: " + opts.after_item_id;
            return false;
        }
        insert_it = target + 1;
    } else if (!opts.before_item_id.empty()) {
        auto target = std::find_if(vec.begin(), vec.end(), [&](const ConversationItem& item) {
            return item.id == opts.before_item_id;
        });
        if (target == vec.end()) {
            if (err) *err = "before_item_id not found: " + opts.before_item_id;
            return false;
        }
        insert_it = target;
    }

    std::unordered_set<std::string> existing_ids;
    existing_ids.reserve(vec.size() + items.size());
    for (const auto& existing : vec) {
        existing_ids.insert(existing.id);
    }

    const int64_t now = unix_now();
    for (auto& item : items) {
        if (item.id.empty()) {
            item.id = next_item_id();
        } else if (existing_ids.count(item.id)) {
            if (err) *err = "duplicate item id: " + item.id;
            return false;
        }
        existing_ids.insert(item.id);
        if (item.type.empty()) item.type = "message";
        if (!item.metadata.is_object()) item.metadata = JsonValue::make_object();
        if (item.created_at == 0) item.created_at = now;
        if (item.updated_at == 0) item.updated_at = item.created_at;
    }

    if (out_added) {
        *out_added = items;
    }
    vec.insert(insert_it,
               std::make_move_iterator(items.begin()),
               std::make_move_iterator(items.end()));
    it->second->updated_at = now;
    touch_conv(it->second);
    return true;
}

std::optional<ConversationItem> ConversationStore::get_item(const std::string& conv_id,
                                                            const std::string& item_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) return std::nullopt;
    touch_conv(it->second);
    for (const auto& item : it->second->items) {
        if (item.id == item_id) return item;
    }
    return std::nullopt;
}

bool ConversationStore::update_item(const std::string& conv_id,
                                    const std::string& item_id,
                                    const ItemPatch& patch,
                                    ConversationItem* out_updated,
                                    std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) {
        if (err) *err = "conversation not found: " + conv_id;
        return false;
    }
    touch_conv(it->second);

    for (auto& item : it->second->items) {
        if (item.id == item_id) {
            if (patch.type.has_value()) item.type = *patch.type;
            if (patch.role.has_value()) item.role = *patch.role;
            if (patch.content.has_value()) item.content = *patch.content;
            if (patch.reasoning.has_value()) item.reasoning = *patch.reasoning;
            if (patch.name.has_value()) item.name = *patch.name;
            if (patch.call_id.has_value()) item.call_id = *patch.call_id;
            if (patch.arguments_json.has_value()) item.arguments_json = *patch.arguments_json;
            if (patch.raw_item.has_value()) item.raw_item = *patch.raw_item;
            if (patch.metadata.has_value()) {
                apply_metadata_patch(item.metadata, *patch.metadata, patch.replace_metadata);
            }
            const int64_t now = unix_now();
            item.updated_at = now;
            it->second->updated_at = now;
            if (out_updated) *out_updated = item;
            return true;
        }
    }

    if (err) *err = "item not found: " + item_id;
    return false;
}

bool ConversationStore::delete_item(const std::string& conv_id,
                                    const std::string& item_id,
                                    std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) {
        if (err) *err = "conversation not found: " + conv_id;
        return false;
    }
    touch_conv(it->second);

    auto& vec = it->second->items;
    for (auto vit = vec.begin(); vit != vec.end(); ++vit) {
        if (vit->id == item_id) {
            vec.erase(vit);
            it->second->updated_at = unix_now();
            return true;
        }
    }
    if (err) *err = "item not found: " + item_id;
    return false;
}

bool ConversationStore::replace_items(const std::string& conv_id,
                                      std::vector<ConversationItem> new_items,
                                      std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = conv_index_.find(conv_id);
    if (it == conv_index_.end()) {
        if (err) *err = "conversation not found: " + conv_id;
        return false;
    }
    const int64_t now = unix_now();
    std::unordered_set<std::string> seen_ids;
    seen_ids.reserve(new_items.size());
    for (auto& item : new_items) {
        if (item.id.empty() || seen_ids.count(item.id)) {
            item.id = next_item_id();
        }
        seen_ids.insert(item.id);
        if (item.type.empty()) item.type = "message";
        if (!item.metadata.is_object()) item.metadata = JsonValue::make_object();
        if (item.created_at == 0) item.created_at = now;
        if (item.updated_at == 0) item.updated_at = item.created_at;
    }

    it->second->items = std::move(new_items);
    it->second->updated_at = now;
    touch_conv(it->second);
    return true;
}

StoredResponse ConversationStore::save_response(StoredResponse resp) {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t now = unix_now();
    if (resp.id.empty()) {
        resp.id = next_resp_id();
    }
    if (resp.created_at == 0) {
        resp.created_at = now;
    }
    if (!resp.metadata.is_object()) {
        resp.metadata = JsonValue::make_object();
    }

    auto normalize_list = [&](std::vector<ConversationItem>& list) {
        for (auto& item : list) {
            if (item.id.empty()) item.id = next_item_id();
            if (item.type.empty()) item.type = "message";
            if (!item.metadata.is_object()) item.metadata = JsonValue::make_object();
            if (item.created_at == 0) item.created_at = now;
            if (item.updated_at == 0) item.updated_at = item.created_at;
        }
    };
    normalize_list(resp.input_items);
    normalize_list(resp.output_items);

    auto existing = resp_index_.find(resp.id);
    if (existing != resp_index_.end()) {
        *existing->second = std::move(resp);
        touch_resp(existing->second);
        return *existing->second;
    }

    if (resp_lru_.size() >= cfg_.max_responses && !resp_lru_.empty()) {
        resp_index_.erase(resp_lru_.back().id);
        resp_lru_.pop_back();
    }

    std::string id = resp.id;
    resp_lru_.push_front(std::move(resp));
    resp_index_[id] = resp_lru_.begin();
    return resp_lru_.front();
}

std::optional<StoredResponse> ConversationStore::get_response(const std::string& resp_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = resp_index_.find(resp_id);
    if (it == resp_index_.end()) return std::nullopt;
    touch_resp(it->second);
    return *it->second;
}

bool ConversationStore::delete_response(const std::string& resp_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = resp_index_.find(resp_id);
    if (it == resp_index_.end()) return false;
    resp_lru_.erase(it->second);
    resp_index_.erase(it);
    return true;
}

bool ConversationStore::get_response_input_items(const std::string& resp_id,
                                                 std::vector<ConversationItem>& out_items,
                                                 std::string* err) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = resp_index_.find(resp_id);
    if (it == resp_index_.end()) {
        if (err) *err = "response not found: " + resp_id;
        return false;
    }
    touch_resp(it->second);
    out_items = it->second->input_items;
    return true;
}

bool ConversationStore::resolve_history_chain(const std::string& previous_response_id,
                                              std::vector<ConversationItem>& out_history,
                                              std::string* err,
                                              size_t max_depth) const {
    out_history.clear();
    if (previous_response_id.empty()) {
        return true;
    }

    const size_t depth_limit = std::min<size_t>(max_depth, kMaxHistoryChainDepth);
    if (depth_limit == 0) {
        if (err) *err = "previous_response_id chain depth limit is 0";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const StoredResponse*> chain;
    std::unordered_set<std::string> visited;

    std::string cur_id = previous_response_id;
    while (!cur_id.empty()) {
        if (visited.count(cur_id)) {
            if (err) *err = "cycle detected in previous_response_id chain at: " + cur_id;
            return false;
        }
        if (chain.size() >= depth_limit) {
            if (err) *err = "previous_response_id chain exceeds maximum depth (" +
                            std::to_string(depth_limit) + ")";
            return false;
        }
        visited.insert(cur_id);

        auto it = resp_index_.find(cur_id);
        if (it == resp_index_.end()) {
            if (err) *err = "referenced response not found: " + cur_id;
            return false;
        }
        touch_resp(it->second);
        chain.push_back(&(*it->second));
        cur_id = it->second->previous_response_id;
    }

    std::reverse(chain.begin(), chain.end());
    for (const StoredResponse* resp : chain) {
        out_history.insert(out_history.end(), resp->input_items.begin(), resp->input_items.end());
        out_history.insert(out_history.end(), resp->output_items.begin(), resp->output_items.end());
    }
    return true;
}

std::optional<std::vector<ConversationItem>> ConversationStore::resolve_history_chain(
    const std::string& previous_response_id,
    size_t max_depth) const
{
    std::vector<ConversationItem> hist;
    if (!resolve_history_chain(previous_response_id, hist, nullptr, max_depth)) {
        return std::nullopt;
    }
    return hist;
}

size_t ConversationStore::conversation_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return conv_lru_.size();
}

size_t ConversationStore::response_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return resp_lru_.size();
}

void ConversationStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    conv_lru_.clear();
    conv_index_.clear();
    conv_order_.clear();
    resp_lru_.clear();
    resp_index_.clear();
}

}  // namespace qwen4
