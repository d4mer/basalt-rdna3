#include "../../rdna3/gguf-worker/protocol.hpp"
#include <cassert>
#include <string>

int main() {
    using namespace basalt::gguf_worker;
    Request r;
    std::string error;
    assert(parse_gen("GEN 32 1,42,2147483647", r, error));
    assert(r.max_new == 32 && r.tokens.size() == 3 && r.tokens[1] == 42);
    assert(parse_gen("GEN 7 temperature=0.7 top_p=0.9 top_k=40 min_p=0.05 seed=17 1,2", r, error));
    assert(r.max_new == 7 && r.seed == 17 && r.top_k == 40);
    assert(parse_gen("GEN 7 reply=2 1,2,3", r, error));
    assert(!parse_gen("GEN 7 reply=4 1,2,3", r, error));
    for (const auto *bad : {"GEN 0 1", "GEN 1 1,", "GEN 1 ,1", "GEN 1 1,,2", "GEN 1 -1",
                            "GEN 1 2147483648", "GEN 1 grammar={} 1", "GEN 1 temperature=nan 1",
                            "GEN 1 temperature=-1 1", "GEN 1 top_p=2 1", "GEN 1 top_k=-2 1",
                            "GEN 1 seed=3 seed=5 1", "GEN 1 penalty_repeat=1.1 1",
                            "GEN 1", "BGEN 0 1 2", "GEN 2 1 extra"}) {
        assert(!parse_gen(bad, r, error));
        assert(!error.empty());
    }
    InputQueue queue;
    queue.push("GEN 3 1,2");
    queue.push("STOP");
    InputQueue::Item item;
    assert(queue.next(item) && item.line == "GEN 3 1,2" && item.cancel->load());
    queue.finish();
    queue.push("GEN 3 4,5");
    assert(queue.next(item) && !item.cancel->load());
    queue.push("STOP");
    assert(item.cancel->load());
    queue.finish();
    queue.push("QUIT");
    assert(queue.next(item) && item.line == "QUIT");
    queue.close();
    assert(!queue.next(item));
}
