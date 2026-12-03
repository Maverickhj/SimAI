// Synthetic fixtures only. Run with a private temporary directory argument.
#include "astra-sim/system/CommLatencyTable.hh"

#include <fstream>
#include <iostream>
#include <limits>
#include <string>

using AstraSim::CommLatencyTable;
using AstraSim::CommLatencyTableError;
using Group = CommLatencyTable::Group;
using Op = CommLatencyTable::Op;

static void require(bool condition, const std::string& reason) {
  if (!condition) throw std::runtime_error(reason);
}

template <typename Function>
static void fails(Function function, const std::string& message) {
  try {
    function();
  } catch (const CommLatencyTableError& error) {
    require(std::string(error.what()).find(message) != std::string::npos,
            std::string("wrong diagnostic: ") + error.what());
    return;
  }
  throw std::runtime_error("expected failure: " + message);
}

int main(int argc, char** argv) try {
  require(argc == 2, "usage: comm_latency_table_parser_test PRIVATE_TMP_DIR");
  const std::string path = std::string(argv[1]) + "/synthetic-parser.csv";
  const std::string header = "group,nranks,op,bytes,latency_ns\n";
  const auto save = [&](const std::string& text) {
    std::ofstream output(path, std::ios::binary);
    output << text;
    output.close();
    require(!output.fail(), "cannot write fixture");
  };
  save(header + "TP,4,ALLREDUCE,1048576,2345678\n"
                "TP,4,ALLGATHER,1048576,3456789\n"
                "DP,4,ALLREDUCE,1048576,4567891\n"
                "TP,2,ALLREDUCE,1048576,5678912\n"
                "TP,4,ALLREDUCE,18446744073709551615,18446744073709551615\n");
  const CommLatencyTable table(path);
  save("invalid after construction\n");
  for (int i = 0; i < 100; ++i) {
    require(table.lookup(Group::TP, 4, Op::ALLREDUCE, 1048576) == 2345678,
            "repeated lookup must use the loaded value, not reopen the file");
    require(table.lookup(Group::TP, 4, Op::ALLGATHER, 1048576) == 3456789,
            "operation is part of the key");
  }
  require(table.lookup(Group::DP, 4, Op::ALLREDUCE, 1048576) == 4567891,
          "group is part of the key");
  require(table.lookup(Group::TP, 2, Op::ALLREDUCE, 1048576) == 5678912,
          "rank count is part of the key");
  require(table.lookup(Group::TP, 4, Op::ALLREDUCE,
                       std::numeric_limits<std::uint64_t>::max()) ==
              std::numeric_limits<std::uint64_t>::max(), "uint64 values must be exact");
  fails([&] { table.lookup(Group::TP, 4, Op::ALLREDUCE, 1048577); },
        "missing key group=TP,nranks=4,op=ALLREDUCE,bytes=1048577");
  fails([&] { table.lookup(Group::EP, 4, Op::ALLREDUCE, 1048576); }, "group=EP");
  fails([&] { table.lookup(Group::TP, 8, Op::ALLREDUCE, 1048576); }, "nranks=8");
  fails([&] { table.lookup(Group::TP, 4, Op::ALLTOALL, 1048576); }, "op=ALLTOALL");
  fails([&] { CommLatencyTable missing(path + ".missing"); }, "cannot open");

  const auto invalid = [&](const std::string& text, const std::string& reason) {
    save(text);
    fails([&] { CommLatencyTable rejected(path); }, reason);
  };
  invalid("", "missing CSV header");
  invalid(header, "no data rows");
  invalid("group,nranks,op,bytes,latency\n", "expected exact header");
  invalid(header + "\n", "exactly 5");
  invalid(header + "TP,4,ALLREDUCE,1048576\n", "exactly 5");
  invalid(header + "TP,4,ALLREDUCE,1048576,123,extra\n", "exactly 5");
  invalid(header + "TP,4,ALLREDUCE,1048576,123\nTP,04,ALLREDUCE,01048576,456\n", "duplicate key");
  invalid(header + "tp,4,ALLREDUCE,1048576,123\n", "invalid group");
  invalid(header + "NONE,4,ALLREDUCE,1048576,123\n", "invalid group");
  invalid(header + "TP,4,allreduce,1048576,123\n", "invalid op");
  invalid(header + "TP,4,NONE,1048576,123\n", "invalid op");
  for (const std::string value : {"", "0", "-1", "+1", "1.5", "1e3", "nan", "inf",
                                  " 1", "1 ", "\"1\"", "18446744073709551616"}) {
    invalid(header + "TP,4,ALLREDUCE,1048576," + value + "\n", "invalid latency_ns");
    invalid(header + "TP,4,ALLREDUCE," + value + ",123\n", "invalid bytes");
    invalid(header + "TP," + value + ",ALLREDUCE,1048576,123\n", "invalid nranks");
  }
  invalid(header + "TP,2147483648,ALLREDUCE,1048576,123\n", "invalid nranks");
  invalid(header + "TP,4,ALLREDUCE,1048576,123\nDP,4,ALLREDUCE,0,123\n",
          "'" + path + "': line 3: invalid bytes");
  save("group,nranks,op,bytes,latency_ns\r\nTP,4,ALLREDUCE,1048576,123\r\n");
  const CommLatencyTable crlf(path);
  require(crlf.lookup(Group::TP, 4, Op::ALLREDUCE, 1048576) == 123, "CRLF CSV");
  save(header + "EP,2147483647,REDUCESCATTER,1,1\n"
                "DP_EP,1,ALLTOALL,1,2\nPP,1,ALLREDUCEALLTOALL,1,3\n"
                "TP,1,ALLREDUCENVLS,1,4");
  const CommLatencyTable remaining(path);
  require(remaining.lookup(Group::EP, std::numeric_limits<int>::max(), Op::REDUCESCATTER, 1) == 1,
          "INT_MAX ranks and positive one-byte rows");
  require(remaining.lookup(Group::DP_EP, 1, Op::ALLTOALL, 1) == 2, "DP_EP and all-to-all");
  require(remaining.lookup(Group::PP, 1, Op::ALLREDUCEALLTOALL, 1) == 3, "PP parser key");
  require(remaining.lookup(Group::TP, 1, Op::ALLREDUCENVLS, 1) == 4, "NVLS and no final newline");
  std::cout << "PASS: exact keys, immutable repeated lookups, strict CSV, ranges, duplicates and failures\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
