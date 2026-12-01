#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

namespace {

constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr double pi = 3.14159265358979323846;

struct Calibration {
    double fx, fy, cx, cy, target_width;
    double wheelbase, camera_forward, camera_right;
    double yaw, pitch, roll, threshold;
};

struct Frame {
    int grid_width, grid_height, width, height;
    double previous_x, previous_y, search_radius;
    std::vector<double> grid;
};

struct Measurement {
    std::vector<unsigned char> mask;
    std::size_t area = 0;
    bool clipped = false;
    double u = missing, v = missing, pixel_width = missing, left = missing, right = missing;
    double z = missing, x = missing, y = missing, bearing = missing, elevation = missing;
    double rear_forward = missing, front_forward = missing, axle_right = missing, axle_bearing = missing;
    double camera_range = missing, rear_range = missing, steering = missing;
};

struct Interpolation {
    int low, high;
    double fraction;
};

std::vector<Interpolation> interpolation_axis(int grid_size, int image_size) {
    std::vector<Interpolation> axis;
    axis.reserve(image_size);
    for (int pixel = 0; pixel < image_size; ++pixel) {
        const double point = std::clamp((pixel + 0.5) * grid_size / image_size - 0.5,
                                        0.0, static_cast<double>(grid_size - 1));
        const int low = static_cast<int>(point);
        axis.push_back({low, std::min(low + 1, grid_size - 1), point - low});
    }
    return axis;
}

double interpolate(double a, double b, double fraction) {
    return a + (b - a) * fraction;
}

std::vector<float> interpolate_similarity(const Frame& frame) {
    const auto xs = interpolation_axis(frame.grid_width, frame.width);
    const auto ys = interpolation_axis(frame.grid_height, frame.height);
    std::vector<float> scores;
    scores.reserve(static_cast<std::size_t>(frame.width) * frame.height);
    for (const auto& y : ys) {
        const auto top = y.low * frame.grid_width;
        const auto bottom = y.high * frame.grid_width;
        for (const auto& x : xs) {
            scores.push_back(static_cast<float>(interpolate(
                interpolate(frame.grid[top + x.low], frame.grid[top + x.high], x.fraction),
                interpolate(frame.grid[bottom + x.low], frame.grid[bottom + x.high], x.fraction),
                y.fraction)));
        }
    }
    return scores;
}

Measurement select_region(const Frame& frame, const std::vector<float>& scores, float threshold) {
    const bool has_previous = frame.previous_x >= 0 && frame.previous_y >= 0;
    const int previous_pixel = has_previous
        ? static_cast<int>(std::lround(frame.previous_y)) * frame.width
            + static_cast<int>(std::lround(frame.previous_x))
        : -1;
    const double max_distance_squared = frame.search_radius * frame.search_radius;
    std::vector<unsigned char> visited(scores.size());
    std::vector<int> queue, best_pixels;
    std::pair<int, double> best_rank{2, std::numeric_limits<double>::infinity()};
    Measurement result;

    for (int start = 0; start < static_cast<int>(scores.size()); ++start) {
        if (visited[start] || scores[start] < threshold) {
            continue;
        }

        queue.clear();
        queue.push_back(start);
        visited[start] = 1;
        double sum_x = 0, sum_y = 0, sum_score = 0;
        bool contains_previous = false;

        for (std::size_t head = 0; head < queue.size(); ++head) {
            const int pixel = queue[head];
            const int x = pixel % frame.width, y = pixel / frame.width;
            sum_x += x;
            sum_y += y;
            sum_score += scores[pixel];
            contains_previous |= pixel == previous_pixel;

            for (int ny = std::max(0, y - 1); ny <= std::min(frame.height - 1, y + 1); ++ny) {
                for (int nx = std::max(0, x - 1); nx <= std::min(frame.width - 1, x + 1); ++nx) {
                    const int neighbor = ny * frame.width + nx;
                    if (!visited[neighbor] && scores[neighbor] >= threshold) {
                        visited[neighbor] = 1;
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        const double u = sum_x / queue.size(), v = sum_y / queue.size();
        const double dx = u - frame.previous_x, dy = v - frame.previous_y;
        const double distance_squared = dx * dx + dy * dy;
        if (has_previous && !contains_previous && distance_squared > max_distance_squared) {
            continue;
        }
        const auto rank = has_previous ? std::make_pair(contains_previous ? 0 : 1, distance_squared)
                                       : std::make_pair(0, -sum_score);
        if (rank < best_rank) {
            best_rank = rank;
            best_pixels = queue;
            result.area = queue.size();
            result.u = u;
            result.v = v;
        }
    }

    if (!best_pixels.empty()) {
        result.mask.resize(scores.size());
        for (const int pixel : best_pixels) {
            result.mask[pixel] = 1;
        }
    }
    return result;
}

double threshold_crossing(int x, float a, float b, float threshold) {
    const double difference = static_cast<double>(b) - a;
    if (std::abs(difference) < 1e-8) {
        return x + 0.5;
    }
    return x + (threshold - a) / difference;
}

void measure_width(Measurement& result, const Frame& frame, const std::vector<float>& scores, float threshold) {
    const int start = static_cast<int>(std::lround(result.v)) * frame.width;
    int left = 0, right = frame.width - 1;
    while (left < frame.width && !result.mask[start + left]) {
        ++left;
    }
    if (left == frame.width) {
        return;
    }
    while (!result.mask[start + right]) {
        --right;
    }
    // Depth uses the horizontal span on this row, even if the mask reaches the top or bottom.
    if (left == 0 || right == frame.width - 1) {
        result.clipped = true;
        return;
    }
    const double edge_left = threshold_crossing(left - 1, scores[start + left - 1], scores[start + left], threshold);
    const double edge_right = threshold_crossing(right, scores[start + right], scores[start + right + 1], threshold);
    if (edge_right > edge_left) {
        result.left = edge_left;
        result.right = edge_right;
        result.pixel_width = edge_right - edge_left;
    }
}

void project(Measurement& result, const Calibration& calibration) {
    if (calibration.fx <= 0 || calibration.fy <= 0) {
        return;
    }
    const double x_ray = (result.u - calibration.cx) / calibration.fx;
    const double y_ray = (result.v - calibration.cy) / calibration.fy;
    result.bearing = std::atan(x_ray) * 180 / pi;
    result.elevation = std::atan2(-y_ray, std::hypot(x_ray, 1.0)) * 180 / pi;
    if (!std::isfinite(result.pixel_width) || calibration.target_width <= 0) {
        return;
    }

    result.z = calibration.fx * calibration.target_width / result.pixel_width;
    result.x = x_ray * result.z;
    result.y = y_ray * result.z;
    result.camera_range = std::hypot(result.x, result.z);
    if (calibration.wheelbase <= 0) {
        return;
    }

    // Camera axes point right, down and forward. Apply roll, down-positive pitch, then right-positive yaw.
    const double roll = calibration.roll * pi / 180;
    const double pitch = calibration.pitch * pi / 180;
    const double yaw = calibration.yaw * pi / 180;
    const double right_after_roll = std::cos(roll) * result.x - std::sin(roll) * result.y;
    const double down_after_roll = std::sin(roll) * result.x + std::cos(roll) * result.y;
    const double forward_after_pitch = std::cos(pitch) * result.z - std::sin(pitch) * down_after_roll;
    result.axle_right = std::cos(yaw) * right_after_roll + std::sin(yaw) * forward_after_pitch
        + calibration.camera_right;
    result.rear_forward = std::cos(yaw) * forward_after_pitch - std::sin(yaw) * right_after_roll
        + calibration.camera_forward;
    result.front_forward = result.rear_forward - calibration.wheelbase;
    result.axle_bearing = std::atan2(result.axle_right, result.rear_forward) * 180 / pi;
    result.rear_range = std::hypot(result.axle_right, result.rear_forward);
    if (result.rear_forward > 0) {
        // Bicycle-model steering toward the target, with the rear axle as the pursuit origin.
        result.steering = std::atan2(2 * calibration.wheelbase * result.axle_right,
                                     result.rear_range * result.rear_range) * 180 / pi;
    }
}

Measurement measure(const Frame& frame, const Calibration& calibration) {
    const auto threshold = static_cast<float>(calibration.threshold);
    if (*std::max_element(frame.grid.begin(), frame.grid.end()) < threshold) {
        return {};
    }
    const auto scores = interpolate_similarity(frame);
    auto result = select_region(frame, scores, threshold);
    if (result.area) {
        measure_width(result, frame, scores, threshold);
        project(result, calibration);
    }
    return result;
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout << std::setprecision(12);
    Calibration calibration{};
    if (!(std::cin >> calibration.fx >> calibration.fy >> calibration.cx >> calibration.cy
          >> calibration.target_width >> calibration.wheelbase >> calibration.camera_forward
          >> calibration.camera_right >> calibration.yaw >> calibration.pitch >> calibration.roll
          >> calibration.threshold)) {
        return 1;
    }

    Frame frame{};
    while (std::cin >> frame.grid_width >> frame.grid_height >> frame.width >> frame.height
                    >> frame.previous_x >> frame.previous_y >> frame.search_radius) {
        if (frame.grid_width <= 0 || frame.grid_height <= 0 || frame.width <= 0 || frame.height <= 0
            || static_cast<long long>(frame.grid_width) * frame.grid_height > 65536
            || static_cast<long long>(frame.width) * frame.height > 16777216) {
            return 1;
        }
        frame.grid.resize(static_cast<std::size_t>(frame.grid_width) * frame.grid_height);
        for (double& score : frame.grid) {
            if (!(std::cin >> score) || !std::isfinite(score)) {
                return 1;
            }
        }

        const auto start = std::chrono::steady_clock::now();
        const auto result = measure(frame, calibration);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << result.area << ' ' << result.clipped << ' ' << result.u << ' ' << result.v << ' '
                  << result.pixel_width << ' ' << result.left << ' ' << result.right << ' '
                  << result.z << ' ' << result.x << ' ' << result.y << ' '
                  << result.bearing << ' ' << result.elevation << ' '
                  << result.rear_forward << ' ' << result.front_forward << ' '
                  << result.axle_right << ' ' << result.axle_bearing << ' '
                  << result.camera_range << ' ' << result.rear_range << ' ' << result.steering << ' '
                  << elapsed_ms << '\n';
        if (result.area) {
            std::cout.write(reinterpret_cast<const char*>(result.mask.data()),
                            static_cast<std::streamsize>(result.mask.size()));
        }
        std::cout.flush();
    }
    return std::cin.eof() ? 0 : 1;
}
