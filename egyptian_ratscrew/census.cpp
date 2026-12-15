// Contract a trick to one edge per possible collector. See census.py.
// Input per line: seats, require-all flag, and the deck in rank characters.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using Hands = array<string, 3>;  // top first, leader in seat zero
const string ranks = "23456789TJQKA";

struct Graph {
  int players;
  bool require_all;
  unordered_map<uint64_t, int> index;
  vector<Hands> states;
  vector<vector<int>> incoming;
  vector<int> finishes, slaps;

  Graph(int p, bool all) : players(p), require_all(all) {}

  // At trick boundaries the pile is empty and the first hand leads. Ordinary
  // ranks can be named in order of appearance. Royals retain their values.
  // A zero nibble ends each hand. At most 10 cards + 3 separators fit.
  int number(const Hands &h) {
    int name[10] = {}, next = 1;
    uint64_t key = 0;
    for (int i = 0; i < players; ++i) {
      for (int c : h[i]) {
        if (c <= 9) {
          if (!name[c]) name[c] = next++;
          c = name[c];
        }
        key = (key << 4) | c;
      }
      key <<= 4;
    }
    auto [it, fresh] = index.emplace(key, int(states.size()));
    if (fresh) {
      states.push_back(h);
      incoming.emplace_back();
    }
    return it->second;
  }

  // Play until a slap, completion of a challenge, or game over. Copy the
  // starting hands because adding new positions can reallocate states.
  void trick(int id, Hands h) {
    int turn = 0, challenger = -1, owed = 0;
    string pile;
    auto collect = [&](int winner) {
      Hands out;
      for (int i = 0; i < players; ++i) out[i] = h[(winner + i) % players];
      out[0] += pile;
      int child = number(out);
      incoming[child].push_back(id);
    };
    for (;;) {
      if (!owed && (pile.empty() || !require_all) &&
          count_if(h.begin(), h.end(), [](const auto &s) { return !s.empty(); }) == 1) {
        finishes.push_back(id);
        return;
      }
      char c = h[turn].front();
      h[turn].erase(0, 1);
      pile += c;
      size_t n = pile.size();
      if ((n >= 2 && c == pile[n-2]) || (n >= 3 && c == pile[n-3])) {
        slaps.push_back(id);
        for (int i = 0; i < players; ++i) collect(i);
        return;
      }
      if (c >= 10) {
        challenger = turn;
        owed = c - 9;
      } else if (owed) {
        if (!--owed || h[turn].empty()) return collect(challenger);
        continue;
      }
      int previous = turn;
      for (int step = 1; step < players; ++step) {
        int seat = (previous + step) % players;
        if (!h[seat].empty()) {
          turn = seat;
          break;
        }
      }
      if (turn == previous && owed) return collect(challenger);
    }
  }

  vector<bool> reaches(vector<int> queue) const {
    vector<bool> seen(states.size());
    for (int id : queue) seen[id] = true;
    for (size_t i = 0; i < queue.size(); ++i) {
      for (int prev : incoming[queue[i]]) {
        if (!seen[prev]) {
          seen[prev] = true;
          queue.push_back(prev);
        }
      }
    }
    return seen;
  }

  void census(string deck) {
    // Every distinct order becomes an even-as-possible round-robin deal.
    // After renaming singletons and equal-sized ordinary ranks, duplicates
    // all have the same multiplicity, including when seats differ in size.
    sort(deck.begin(), deck.end());
    do {
      Hands h;
      for (int i = 0; i < int(deck.size()); ++i) h[i % players] += deck[i];
      number(h);
    } while (next_permutation(deck.begin(), deck.end()));
    int starts = int(states.size());
    for (int i = 0; i < int(states.size()); ++i) trick(i, states[i]);
    auto can_end = reaches(finishes);
    auto can_slap = reaches(slaps);
    vector<int> traps, quiet;
    for (int i = 0; i < int(states.size()); ++i) {
      if (!can_end[i]) traps.push_back(i);
      if (!can_slap[i]) quiet.push_back(i);
    }
    auto can_trap = reaches(traps);
    // A position with no route to quiet play forces infinitely many slaps.
    // Such a position exists iff a closed class contains a slap.
    auto can_quiet = reaches(quiet);
    bool continuing = find(can_quiet.begin(), can_quiet.end(), false) != can_quiet.end();
    int win = 0, stuck = 0;
    for (int i = 0; i < starts; ++i) {
      win += !can_trap[i];
      stuck += !can_end[i];
    }
    cout << win << ' ' << stuck << ' ' << starts - win - stuck << ' ' << continuing << '\n';
  }
};

int main() {
  int players, all;
  string deck;
  while (cin >> players >> all >> deck) {
    if ((players != 2 && players != 3) || (all != 0 && all != 1) ||
        deck.size() < size_t(players) || deck.size() > 10 ||
        deck.find_first_of("JQKA") == string::npos)
      throw invalid_argument("expected 2 or 3 players and at most 10 cards including a royal");
    for (char &c : deck) {
      auto pos = ranks.find(c);
      if (pos == string::npos) throw invalid_argument("unknown rank");
      c = char(pos + 1);
    }
    Graph(players, all).census(deck);
  }
}
