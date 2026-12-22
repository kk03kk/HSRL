// Stream Valgrind Lackey events on stdin. Cache state is per configuration.
// Conditional branches are accepted only if the next PC matches
// target/fallthrough.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using U = std::uint64_t;
struct Counts {
  U n = 0, miss = 0;
  void add(bool wrong, bool warm) {
    if (!warm) {
      ++n;
      miss += wrong;
    }
  }
};
struct Cache : Counts {
  struct Entry {
    U tag = 0, age = 0;
  };
  int kib, ways, line;
  bool fifo;
  std::vector<Entry> entries;
  U tick = 0;
  Cache(int size, int assoc, int bytes, bool queue = false)
      : kib(size), ways(assoc), line(bytes), fifo(queue),
        entries(size * 1024 / bytes) {
    if (entries.empty() || entries.size() % ways)
      throw std::invalid_argument("geometry");
  }
  void access(U addr, unsigned bytes, bool warm = false) {
    for (U b = addr / line; b <= (addr + bytes - 1) / line; ++b) {
      auto set = entries.data() + (b % (entries.size() / ways)) * ways;
      auto victim = set;
      ++tick;
      bool hit = false;
      for (int w = 0; w < ways; ++w) {
        if (set[w].age && set[w].tag == b) {
          hit = true;
          if (!fifo)
            set[w].age = tick;
          break;
        }
        if (set[w].age < victim->age)
          victim = set + w;
      }
      if (!hit)
        *victim = {b, tick};
      add(!hit, warm);
    }
  }
};

struct Predictor : Counts {
  int history_bits;
  U history = 0;
  std::vector<unsigned char> table;
  // Negative history selects a fixed prediction. Zero selects bimodal.
  Predictor(int size, int h) : history_bits(h), table(size, 1) {}
  void branch(U pc, bool taken, bool warm = false) {
    if (history_bits < 0) {
      add((history_bits == -2) != taken, warm);
      return;
    }
    auto &state = table[(pc ^ history) & (table.size() - 1)];
    add((state >= 2) != taken, warm);
    if (taken && state < 3)
      ++state;
    if (!taken && state > 0)
      --state;
    history = ((history << 1) | U(taken)) & ((U(1) << history_bits) - 1);
  }
};

void check(bool ok) {
  if (!ok)
    throw std::runtime_error("model check failed");
}
void tests() {
  Cache seq(1, 1, 64), cross(1, 1, 64), conflict(1, 1, 64);
  for (int i = 0; i < 128; ++i)
    seq.access(i, 1);
  check(seq.n == 128 && seq.miss == 2);
  cross.access(63, 2, true);
  cross.access(63, 2);
  check(cross.n == 2 && !cross.miss);
  for (int i = 0; i < 8; ++i)
    conflict.access((i % 2) * 1024, 4);
  check(conflict.miss == 8);
  for (bool fifo : {false, true}) {
    Cache c(1, 2, 64, fifo);
    for (int a : {0, 512, 0, 1024, 0})
      c.access(a, 4);
    check(c.miss == (fifo ? 4 : 3));
  }
  Predictor constant(8, 0), alt(8, 0), corr(8, 1), linked(16, 1);
  for (int i = 0; i < 100; ++i) {
    constant.branch(0, true);
    alt.branch(0, i % 2 == 0);
    corr.branch(0, i % 2 == 0);
    linked.branch(0, i % 2 == 0, true);
    linked.branch(8, i % 2 == 0);
  }
  check(constant.miss == 1 && alt.miss == 100 && corr.miss == 1 &&
        linked.miss == 1);
}

int main(int argc, char **argv) {
  tests();
  if (argc == 1) {
    std::cout << "tests passed\n";
    return 0;
  }
  if (argc != 3)
    throw std::invalid_argument("model jumps.txt PIE_BIAS");
  U bias = std::stoull(argv[2], nullptr, 0), pc, target;
  std::unordered_map<U, U> jumps;
  std::ifstream file(argv[1]);
  while (file >> std::hex >> pc >> target)
    jumps[pc + bias] = target + bias;
  check(!jumps.empty());
  std::vector<Cache> caches;
  for (int n : {8, 16, 32, 64, 128, 256})
    caches.emplace_back(n, 8, 64);
  for (int w : {1, 2, 4, 16})
    caches.emplace_back(32, w, 64);
  for (int line : {32, 128})
    caches.emplace_back(32, 8, line);
  caches.emplace_back(32, 8, 64, true);
  std::vector<Predictor> preds{{0, -1}, {0, -2}};
  for (int bits : {8, 10, 12, 14})
    for (int hist : {0, 4, 8, bits}) {
      if (hist == 8 && bits == 8 && preds.back().history_bits == 8)
        continue;
      preds.emplace_back(1 << bits, hist);
    }

  std::ios::sync_with_stdio(false);
  U prev = 0, fall = 0, dest = 0, ins = 0, reject = 0;
  constexpr U warmup = 250000, stop = 3250000;
  std::string row;
  while (std::getline(std::cin, row)) {
    if (row.size() < 5)
      continue;
    char op = row[0] == ' ' ? row[1] : row[0];
    if (op != 'I' && op != 'L' && op != 'S' && op != 'M')
      continue;
    char *end;
    U addr = std::strtoull(row.c_str() + 2, &end, 16);
    if (*end != ',')
      continue;
    unsigned len = std::strtoul(end + 1, nullptr, 10);
    check(len > 0 && len <= 4096);
    if (op == 'I') {
      if (dest && dest != fall) {
        if (addr == fall || addr == dest)
          for (auto &p : preds)
            p.branch(prev, addr == dest, ins <= warmup);
        else
          ++reject;
      }
      if (ins == stop)
        break;
      ++ins;
      prev = addr;
      fall = addr + len;
      auto it = jumps.find(addr);
      dest = it == jumps.end() ? 0 : it->second;
    } else {
      for (auto &c : caches) {
        c.access(addr, len, ins <= warmup);
        if (op == 'M')
          c.access(addr, len, ins <= warmup);
      }
    }
  }
  check(ins == stop && preds.front().n > 1000 &&
        reject * 100 < preds.front().n);
  std::cerr << "instructions=" << ins - warmup << " rejected=" << reject
            << "\n";
  std::cout << "model,kib,ways,line,entries,history,events,misses\n";
  for (auto &c : caches)
    std::cout << (c.fifo ? "fifo" : "lru") << ',' << c.kib << ',' << c.ways
              << ',' << c.line << ",0,0," << c.n << ',' << c.miss << '\n';
  for (auto &p : preds)
    std::cout << (p.history_bits == -1   ? "never"
                  : p.history_bits == -2 ? "always"
                  : p.history_bits       ? "gshare"
                                         : "bimodal")
              << ",0,0,0," << p.table.size() << ','
              << std::max(0, p.history_bits) << ',' << p.n << ',' << p.miss
              << '\n';
}
