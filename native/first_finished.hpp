#pragma once
// Two exact routes to one canonical answer, such as a reduced Groebner
// basis, can differ in cost by orders of magnitude in either direction.
#include "groebner.hpp"
#include <chrono>
#include <optional>
#include <stdexcept>
#include <utility>

namespace atlas {
// Run the routes alternately, each under the time limits 25, 100 and 400 ms,
// and return the first answer; then run the first route without a limit. A
// limit only stops a route; it never changes an answer, so the result is
// that of either route. An earlier deadline of the caller still ends the
// whole computation. At most about one second is spent on stopped routes.
template <class First, class Second> auto first_finished(First first, Second second) -> decltype(first()) {
    using Result = decltype(first());
    for (std::chrono::milliseconds limit(25); limit <= std::chrono::milliseconds(400); limit *= 4) {
        for (int route = 0; route < 2; ++route) {
            std::optional<Result> result;
            {
                DeadlineScope trial(std::chrono::steady_clock::now() + limit);
                try {
                    if (route)
                        result.emplace(second());
                    else
                        result.emplace(first());
                } catch (const std::runtime_error &) {
                    if (!trial.expired())
                        throw;
                }
            }
            if (result)
                return std::move(*result);
            check_deadline();
        }
    }
    return first();
}
} // namespace atlas
