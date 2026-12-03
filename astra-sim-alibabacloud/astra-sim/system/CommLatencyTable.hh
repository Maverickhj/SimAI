#ifndef ASTRA_SIM_COMM_LATENCY_TABLE_HH
#define ASTRA_SIM_COMM_LATENCY_TABLE_HH

#include <array>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace AstraSim {

class CommLatencyTableError : public std::runtime_error {
 public:
  explicit CommLatencyTableError(const std::string& message)
      : std::runtime_error(message) {}
};

// Immutable after construction. Values are collective latency in nanoseconds;
// bytes denote the full logical tensor, not per-rank or bus traffic bytes.
class CommLatencyTable {
 public:
  enum class Group { NONE, TP, DP, EP, DP_EP, PP };
  enum class Op {
    NONE, ALLREDUCE, ALLGATHER, REDUCESCATTER, ALLTOALL,
    ALLREDUCEALLTOALL, ALLREDUCENVLS
  };

  explicit CommLatencyTable(const std::string& path) : path_(path) {
    std::ifstream input(path);
    if (!input) {
      throw CommLatencyTableError("comm-latency-table '" + path + "': cannot open");
    }
    std::string line;
    if (!std::getline(input, line)) {
      fail(1, "missing CSV header");
    }
    strip_cr(line);
    if (line != "group,nranks,op,bytes,latency_ns") {
      fail(1, "expected exact header group,nranks,op,bytes,latency_ns");
    }
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
      ++line_number;
      strip_cr(line);
      const auto fields = split(line, line_number);
      Group group = Group::NONE;
      for (Group candidate : {Group::TP, Group::DP, Group::EP, Group::DP_EP, Group::PP}) {
        if (fields[0] == group_name(candidate)) group = candidate;
      }
      if (group == Group::NONE) fail(line_number, "invalid group '" + fields[0] + "'");
      Op op = Op::NONE;
      for (Op candidate : {Op::ALLREDUCE, Op::ALLGATHER, Op::REDUCESCATTER,
                           Op::ALLTOALL, Op::ALLREDUCEALLTOALL, Op::ALLREDUCENVLS}) {
        if (fields[2] == op_name(candidate)) op = candidate;
      }
      if (op == Op::NONE) fail(line_number, "invalid op '" + fields[2] + "'");
      const auto nranks = positive_integer(fields[1], "nranks", line_number,
                                           std::numeric_limits<int>::max());
      const auto bytes = positive_integer(fields[3], "bytes", line_number);
      const auto latency = positive_integer(fields[4], "latency_ns", line_number);
      const Key key(group, static_cast<int>(nranks), op, bytes);
      if (!entries_.emplace(key, latency).second) {
        fail(line_number, "duplicate key " + describe(group, nranks, op, bytes));
      }
    }
    if (input.bad()) fail(line_number, "error reading CSV");
    if (entries_.empty()) fail(2, "table has no data rows");
  }

  std::uint64_t lookup(Group group, int nranks, Op op, std::uint64_t bytes) const {
    const auto entry = entries_.find(Key(group, nranks, op, bytes));
    if (entry == entries_.end()) {
      throw CommLatencyTableError("comm-latency-table '" + path_ +
                                  "': missing key " + describe(group, nranks, op, bytes));
    }
    return entry->second;
  }

  std::size_t size() const { return entries_.size(); }

  static const char* group_name(Group group) {
    switch (group) {
      case Group::TP: return "TP";
      case Group::DP: return "DP";
      case Group::EP: return "EP";
      case Group::DP_EP: return "DP_EP";
      case Group::PP: return "PP";
      default: return "NONE";
    }
  }

  static const char* op_name(Op op) {
    switch (op) {
      case Op::ALLREDUCE: return "ALLREDUCE";
      case Op::ALLGATHER: return "ALLGATHER";
      case Op::REDUCESCATTER: return "REDUCESCATTER";
      case Op::ALLTOALL: return "ALLTOALL";
      case Op::ALLREDUCEALLTOALL: return "ALLREDUCEALLTOALL";
      case Op::ALLREDUCENVLS: return "ALLREDUCENVLS";
      default: return "NONE";
    }
  }

 private:
  using Key = std::tuple<Group, int, Op, std::uint64_t>;
  std::string path_;
  std::map<Key, std::uint64_t> entries_;

  static void strip_cr(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
  }

  [[noreturn]] void fail(std::size_t line, const std::string& reason) const {
    throw CommLatencyTableError("comm-latency-table '" + path_ + "': line " +
                                std::to_string(line) + ": " + reason);
  }

  std::array<std::string, 5> split(const std::string& line, std::size_t number) const {
    std::array<std::string, 5> fields;
    std::size_t begin = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
      const auto end = line.find(',', begin);
      if ((i < fields.size() - 1) == (end == std::string::npos)) {
        fail(number, "expected exactly 5 unquoted CSV fields");
      }
      fields[i] = line.substr(begin, end == std::string::npos ? end : end - begin);
      begin = end == std::string::npos ? line.size() : end + 1;
    }
    return fields;
  }

  std::uint64_t positive_integer(
      const std::string& text, const char* field, std::size_t line,
      std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max()) const {
    std::uint64_t value = 0;
    for (char c : text) {
      if (c < '0' || c > '9' || value > (maximum - (c - '0')) / 10) {
        fail(line, std::string("invalid ") + field + " '" + text +
                       "' (expected positive decimal integer in range)");
      }
      value = value * 10 + (c - '0');
    }
    if (value == 0) fail(line, std::string("invalid ") + field + " '" + text + "' (must be positive)");
    return value;
  }

  static std::string describe(Group group, int nranks, Op op, std::uint64_t bytes) {
    return std::string("group=") + group_name(group) + ",nranks=" +
           std::to_string(nranks) + ",op=" + op_name(op) + ",bytes=" + std::to_string(bytes);
  }
};

}  // namespace AstraSim
#endif
