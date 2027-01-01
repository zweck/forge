#include "tokenizer.hpp"
#include <algorithm>
#include <queue>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/utf8.h>
#include <unordered_map>

namespace bv {
using icu::UnicodeString;
static uint64_t pair_key(uint32_t a, uint32_t b) {
    return uint64_t(a) << 32 | b;
}
static string utf8(const UnicodeString &s) {
    string out;
    return s.toUTF8String(out);
}

struct Tokenizer::Bpe {
    std::unique_ptr<icu::RegexPattern> split;
    const icu::Normalizer2 *nfc;
    struct Merge {
        int rank;
        uint32_t id;
    };
    std::unordered_map<uint64_t, Merge> rules;
    std::vector<string> bytes;
    std::array<uint32_t, 256> singles{};
    std::vector<uint32_t> added;
    explicit Bpe(const Json::Value &tok, int vocab) : bytes(vocab) {
        const auto &model = tok["model"];
        const auto &pre = tok["pre_tokenizer"]["pretokenizers"];
        require(model["type"] == "BPE" && model["vocab"].isObject() && model["merges"].isArray() &&
                    model["dropout"].isNull() && !model.get("ignore_merges", false).asBool() &&
                    tok["normalizer"]["type"] == "NFC" && tok["decoder"]["type"] == "ByteLevel" &&
                    pre.size() == 2 && pre[0]["type"] == "Split" && pre[0]["behavior"] == "Isolated" &&
                    pre[0]["invert"] == false && pre[1]["type"] == "ByteLevel" &&
                    pre[1]["use_regex"] == false && pre[1]["add_prefix_space"] == false,
                "expected Qwen3 NFC / Split / ByteLevel BPE");
        UErrorCode status = U_ZERO_ERROR;
        nfc = icu::Normalizer2::getNFCInstance(status);
        split.reset(icu::RegexPattern::compile(
            UnicodeString::fromUTF8(pre[0]["pattern"]["Regex"].asString()), 0, status));
        require(U_SUCCESS(status) && split, "invalid tokenizer split pattern");
        // Inverse GPT byte alphabet. Indices 256+ represent non-printing bytes.
        std::array<int, 512> inverse;
        inverse.fill(-1);
        int reserved = 256;
        for (int b = 0; b < 256; b++) {
            bool literal = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            inverse[literal ? b : reserved++] = b;
        }
        std::unordered_map<string, uint32_t> ids;
        auto bind = [&](const Json::Value &value, const string &data) {
            require(value.isUInt() && value.asUInt() < bytes.size() && !data.empty(),
                    "invalid tokenizer id");
            auto id = value.asUInt();
            require(bytes[id].empty(), "duplicate tokenizer id");
            bytes[id] = data;
            return id;
        };
        singles.fill(UINT32_MAX);
        for (auto it = model["vocab"].begin(); it != model["vocab"].end(); ++it) {
            auto name = it.name();
            string data;
            for (int i = 0, n = int(name.size()); i < n;) {
                UChar32 cp;
                U8_NEXT(name.data(), i, n, cp);
                require(cp >= 0 && cp < int(inverse.size()) && inverse[cp] != -1,
                        "invalid byte alphabet");
                data.push_back(char(inverse[cp]));
            }
            auto id = bind(*it, data);
            ids.emplace(name, id);
            if (data.size() == 1)
                singles[uint8_t(data[0])] = id;
        }
        for (auto id : singles)
            require(id != UINT32_MAX, "incomplete byte alphabet");
        int rank = 0;
        for (const auto &m : model["merges"]) {
            string a, b;
            if (m.isArray() && m.size() == 2) {
                a = m[0].asString();
                b = m[1].asString();
            } else {
                auto line = m.asString();
                auto pos = line.find(' ');
                require(pos != string::npos, "bad BPE merge");
                a = line.substr(0, pos);
                b = line.substr(pos + 1);
            }
            require(ids.count(a) && ids.count(b) && ids.count(a + b), "unknown BPE symbol");
            rules.emplace(pair_key(ids.at(a), ids.at(b)), Merge{rank++, ids.at(a + b)});
        }
        for (const auto &token : tok["added_tokens"]) {
            require(!token["single_word"].asBool() && !token["lstrip"].asBool() &&
                        !token["rstrip"].asBool() && !token["normalized"].asBool(),
                    "unsupported added token flags");
            added.push_back(bind(token["id"], token["content"].asString()));
        }
        std::sort(added.begin(), added.end(),
                  [&](auto a, auto b) { return bytes[a].size() > bytes[b].size(); });
    }
    // Keep candidates in rank/position order. Recheck both operands because
    // merging a neighbour may invalidate an earlier queued pair.
    void merge(const string &part, Ids &out) const {
        struct Node {
            uint32_t id;
            int prev, next;
        };
        using Candidate = std::tuple<int, int, uint64_t, uint32_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> q;
        int n = int(part.size());
        std::vector<Node> nodes(n);
        for (int i = 0; i < n; i++)
            nodes[i] = {singles[uint8_t(part[i])], i - 1, i + 1};
        auto offer = [&](int i) {
            if (i < 0 || nodes[i].next >= n)
                return;
            auto key = pair_key(nodes[i].id, nodes[nodes[i].next].id);
            auto r = rules.find(key);
            if (r != rules.end())
                q.emplace(r->second.rank, i, key, r->second.id);
        };
        for (int i = 0; i < n; i++)
            offer(i);
        while (!q.empty()) {
            auto [rank, i, key, id] = q.top();
            q.pop();
            int j = nodes[i].next;
            if (j >= n || pair_key(nodes[i].id, nodes[j].id) != key)
                continue;
            nodes[i].id = id;
            nodes[i].next = nodes[j].next;
            nodes[j].next = n;
            if (nodes[i].next < n)
                nodes[nodes[i].next].prev = i;
            offer(nodes[i].prev);
            offer(i);
        }
        for (int i = 0; i < n; i = nodes[i].next)
            out.push_back(nodes[i].id);
    }
    void ordinary(const string &text, Ids &result) const {
        if (text.empty())
            return;
        UErrorCode status = U_ZERO_ERROR;
        UnicodeString normalized;
        nfc->normalize(UnicodeString::fromUTF8(text), normalized, status);
        std::unique_ptr<icu::RegexMatcher> matcher(split->matcher(normalized, status));
        require(U_SUCCESS(status) && matcher, "tokenizer initialization failed");
        matcher->setTimeLimit(1000, status);
        int offset = 0;
        while (matcher->find(status)) {
            const int begin = matcher->start(status), end = matcher->end(status);
            if (begin > offset)
                merge(utf8(normalized.tempSubStringBetween(offset, begin)), result);
            merge(utf8(normalized.tempSubStringBetween(begin, end)), result);
            offset = end;
        }
        require(U_SUCCESS(status), "tokenizer regex failed");
        if (offset < normalized.length())
            merge(utf8(normalized.tempSubString(offset)), result);
    }
    Ids encode(const string &text) const {
        require(text.size() <= 16 * 1024 * 1024, "prompt too large");
        Ids result;
        // Match the longest added token at each position. A scan from the
        // beginning for each possible marker would be quadratic on chat logs.
        std::array<bool, 256> starts{};
        for (auto id : added)
            starts[uint8_t(bytes[id][0])] = true;
        size_t plain = 0;
        for (size_t i = 0; i < text.size();) {
            size_t advance = 1;
            if (starts[uint8_t(text[i])]) {
                for (auto id : added) {
                    const auto &marker = bytes[id];
                    if (text.compare(i, marker.size(), marker) == 0) {
                        ordinary(text.substr(plain, i - plain), result);
                        result.push_back(id);
                        advance = marker.size();
                        plain = i + advance;
                        break;
                    }
                }
            }
            i += advance;
        }
        ordinary(text.substr(plain), result);
        return result;
    }
};
Tokenizer::Tokenizer(const fs::path &root, int vocab)
    : impl(std::make_unique<Bpe>(json_file(root / "tokenizer.json"), vocab)) {
}
Tokenizer::~Tokenizer() = default;
Ids Tokenizer::encode(const string &text) const {
    return impl->encode(text);
}
const string &Tokenizer::piece(uint32_t id) const {
    return impl->bytes.at(id);
}
string Tokenizer::decode(const Ids &ids) const {
    string output;
    for (auto id : ids)
        output += piece(id);
    return utf8(UnicodeString::fromUTF8(output));
}
} // namespace bv
