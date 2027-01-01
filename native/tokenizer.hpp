#pragma once
#include "model.hpp"
namespace bv {
class Tokenizer {
    struct Bpe;
    std::unique_ptr<Bpe> impl;

  public:
    Tokenizer(const fs::path &root, int vocab);
    ~Tokenizer();
    Ids encode(const string &) const;
    string decode(const Ids &) const;
    const string &piece(uint32_t id) const;
};
} // namespace bv
