#include <sc/ai/facedetector.h>
#include <sc/ai/onnx.h>
#include <sc/image/image_quality.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <numbers>
#include <optional>
#include <stdexcept>

using namespace std;

namespace sc::ai {
    namespace impl {
        static array STRIDES = {8, 16, 32};
        constexpr int stride = 32;
#ifdef __APPLE__
        // CoreML fixes the input size it first sees; other providers take any of these.
        vector<size_i> valid_sizes = {{640, 640}};
#else
        vector<size_i> valid_sizes = {
            {128, 128},
            {320, 320},
            {640, 640},
            {1024, 640},
            {640, 1024},
            {1024, 1024},
        };
#endif
        const array<point, 5> ARC_FACE_TEMPLATE = {
            {
                {38.2946f, 51.6963f},
                {73.5318f, 51.5014f},
                {56.0252f, 71.7366f},
                {41.5493f, 92.3655f},
                {70.7299f, 92.2041f}
            }
        };

        struct layer_info {
            const int stride;
            const size_i grid_size;

            layer_info(const int stride, const size_i &image_size)
                : stride(stride),
                  grid_size(get_grid_size(stride, image_size)) {
            }

            [[nodiscard]] int detection_count() const {
                return grid_size.area() * 2;
            }

            [[nodiscard]] point cell_center(const int detection_index) const {
                const int cell_index = detection_index / 2;
                return {
                    cell_index % grid_size.width() * stride,
                    cell_index / grid_size.width() * stride
                };
            }

        private:
            static size_i get_grid_size(const int stride, const size_i &image_size) {
                if (stride <= 0 || image_size.width() % stride != 0 || image_size.height() % stride != 0)
                    throw invalid_argument{"Face detector image dimensions must be divisible by the stride"};
                return {image_size.width() / stride, image_size.height() / stride};
            }
        };

        struct detection {
            percent score;
            array<point, 5> landmarks;
            rect box;

            detection(const float confidence, const int index,
                      const layer_info &layer, const float *box_data,
                      const float *landmark_data) : score(confidence, 0) {
                const point center = layer.cell_center(index);
                const float *box_offsets = box_data + index * 4;
                box = rect::ltrb(-box_offsets[0], -box_offsets[1], box_offsets[2], box_offsets[3]) *
                      layer.stride + center;
                for (size_t i = 0; i < landmarks.size(); ++i) {
                    landmarks[i] = center + point{
                                       landmark_data[index * 10 + i * 2],
                                       landmark_data[index * 10 + i * 2 + 1]
                                   } * layer.stride;
                }
            }

            [[nodiscard]] bool overlaps(const detection &rhs) const {
                return box.iou(rhs.box) > 0.2;
            }
        };

        class face_impl {
        public:
            explicit face_impl(const int gpu) : detector("det_10g.onnx", true, gpu),
                                                extractor("w600k_r50.onnx", true, gpu) {
#ifndef NDEBUG
                onnx::show_providers();
                detector.show_shapes();
                extractor.show_shapes();
#endif
            }

            void set_threshold(const float threshold) { threshold_ = threshold; }

            void set_max_faces(const int max_faces) { max_faces_ = max_faces; }

            static image::picture extract_face(const detection &detection, const image::picture &img) {
                return img.warp(detection.landmarks, ARC_FACE_TEMPLATE, {112, 112});
            }

            static void annotate_face(const detection &detection, image::picture &img) {
                img.draw(detection.box, graphics::stroke{color::Blue, 2});
                const point label_position{static_cast<double>(detection.box.left()),
                                           std::max(20.0, static_cast<double>(detection.box.top()) - 5)};
                img.draw(graphics::text{detection.score, label_position, {"sans-serif", 16}}, color::Blue);
                for (const auto &landmark: detection.landmarks) img.draw(circle{landmark, 1}, graphics::stroke{color::Green, 2});
            }

            vector<face> process_detections(const vector<const float *> &outputs, const image::picture &img,
                                            const bool include_face_images) {
                vector<layer_info> layers;
                layers.reserve(STRIDES.size());
                const auto image_size = img.size();
                for (const int stride_size: STRIDES) layers.emplace_back(stride_size, image_size);

                vector<detection> candidates;
                for (size_t layer = 0; layer < layers.size(); ++layer) {
                    const float *scores = outputs[layer];
                    for (int index = 0; index < layers[layer].detection_count(); ++index) {
                        if (scores[index] < threshold_) continue;
                        candidates.emplace_back(scores[index], index, layers[layer],
                                                outputs[3 + layer],
                                                outputs[6 + layer]);
                    }
                }

                ranges::sort(candidates, [](const detection &lhs, const detection &rhs) {
                    return lhs.score > rhs.score;
                });

                for (const auto &candidate: candidates) {
                    const auto overlaps = ranges::any_of(detections, [&candidate](const detection &selected_detection) {
                        return candidate.overlaps(selected_detection);
                    });
                    if (overlaps) continue;
                    detections.push_back(candidate);
                    if (detections.size() == max_faces_) break;
                }
                vector<face> result;
                result.reserve(detections.size());
                // A face whose features are unusable (zero or non-finite, which face refuses) is left out,
                // with its detection, so one bad face doesn't lose the others and boxes()/annotated() match.
                vector<detection> kept;
                kept.reserve(detections.size());
                for (const auto &detection: detections) {
                    auto aligned_face = extract_face(detection, img);
                    const auto features = extractor.process_image(aligned_face)[0].data;
                    try {
                        if (include_face_images) result.emplace_back(features, aligned_face);
                        else result.emplace_back(features);
                    } catch (const invalid_argument &) {
                        continue;
                    }
                    kept.push_back(detection);
                    sharpness_.push_back(sharpness_of(aligned_face));
                }
                detections = std::move(kept);
                return result;
            }

            vector<face> run(const string &image_filename, const bool include_face_images) {
                const image::picture input{image_filename};
                return run(input, include_face_images);
            }

            // The variance of the Laplacian over the whole aligned face (one cell, no scaling: it is 112 x 112).
            static double sharpness_of(const image::picture &aligned_face) {
                image::quality::limits whole;
                whole.grid_columns = whole.grid_rows = 1;
                return image::quality::of(aligned_face, whole).sharpness;
            }

            vector<face> run(const image::picture &source, const bool include_face_images) {
                detections.clear();
                sharpness_.clear();
                if (source.empty()) throw invalid_argument{"Cannot detect faces in an empty image"};
                original = source;
                image::picture input{*original};
                input.snap_to_size(stride, valid_sizes);
                // How the letterboxed copy maps back onto the image (boxes())
                const auto from = original->size(), to = input.size();
                padding_ = input.padding();
                scale_ = std::min(static_cast<double>(to.width() - 2 * padding_.width()) / from.width(),
                                  static_cast<double>(to.height() - 2 * padding_.height()) / from.height());
                auto out = detector.process_image(input);
                vector<const float *> result;
                for (const auto &o: out) result.push_back(o.data);
                return process_detections(result, input, include_face_images);
            }

            [[nodiscard]] image::picture annotated() const {
                if (!original) throw runtime_error("No image has been detected");
                image::picture result{*original};
                result.snap_to_size(stride, valid_sizes);
                for (const auto &detection: detections) annotate_face(detection, result);
                return result;
            }

            [[nodiscard]] vector<rect> boxes() const {
                vector<rect> out;
                if (scale_ <= 0) return out;
                for (const auto &detection: detections) {
                    const auto &box = detection.box;
                    out.emplace_back((box.left() - padding_.width()) / scale_, (box.top() - padding_.height()) / scale_,
                                     box.width() / scale_, box.height() / scale_);
                }
                return out;
            }

            [[nodiscard]] point to_image(const point &p) const {
                return {(p.x() - padding_.width()) / scale_, (p.y() - padding_.height()) / scale_};
            }

            [[nodiscard]] vector<face_details> details() const {
                vector<face_details> out;
                if (scale_ <= 0) return out;
                const auto boxes = this->boxes();
                for (size_t i = 0; i < detections.size(); ++i) {
                    face_details each;
                    each.box = boxes[i];
                    each.score = detections[i].score;
                    each.score.decimals(1);
                    for (size_t l = 0; l < each.landmarks.size(); ++l) each.landmarks[l] = to_image(detections[i].landmarks[l]);
                    each.sharpness = sharpness_[i];
                    std::tie(each.yaw, each.pitch) = head_pose(each.landmarks);
                    out.push_back(each);
                }
                return out;
            }

            onnx detector;
            onnx extractor;
            vector<detection> detections;
            vector<double> sharpness_; // each kept detection's aligned face's
            optional<image::picture> original;
            size_i padding_{0, 0};
            double scale_ = 0;

        private:
            float threshold_{0.6f};
            size_t max_faces_{2};
        };
    }

    bool face_details::frontal(const double within) const {
        return std::abs(yaw) <= within && std::abs(pitch) <= within;
    }

    std::pair<double, double> head_pose(const std::array<point, 5> &landmarks) {
        // Turn the points about the eyes' midpoint so the eyes are level (no roll).
        const point &left_eye = landmarks[0], &right_eye = landmarks[1];
        const double ex = right_eye.x() - left_eye.x(), ey = right_eye.y() - left_eye.y();
        const double eye_distance = std::hypot(ex, ey);
        if (eye_distance <= 0) return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
        const double c = ex / eye_distance, s = ey / eye_distance;
        const double mx = (left_eye.x() + right_eye.x()) / 2, my = (left_eye.y() + right_eye.y()) / 2;
        const auto level = [&](const point &p) {
            const double x = p.x() - mx, y = p.y() - my;
            return std::pair{x * c + y * s, -x * s + y * c};
        };
        const auto [nose_x, nose_y] = level(landmarks[2]);
        const auto [left_mouth_x, left_mouth_y] = level(landmarks[3]);
        const auto [right_mouth_x, right_mouth_y] = level(landmarks[4]);
        const double mouth_x = (left_mouth_x + right_mouth_x) / 2, mouth_y = (left_mouth_y + right_mouth_y) / 2;
        // A face's nose tip stands about half the eyes' distance in front of the eyes and mouth, and the
        // mouth is about 1.15 eye distances below the eyes. Turned by an angle, the nose moves sideways
        // (or up and down) by depth x sin, while the face's own lengths shrink by cos: tan(angle) is the
        // nose's offset from where a frontal face has it, over the depth.
        constexpr double depth = 0.5;                    // the nose, in eye distances
        constexpr double frontal_nose_height = 0.495;    // the nose's height between the eyes (0) and the mouth (1), facing the camera (ArcFace template)
        constexpr double degrees = 180 / std::numbers::pi;
        const double sideways = nose_x - mouth_x / 2; // from the line through the eyes' and the mouth's middles, at about the nose's height
        const double yaw = std::atan2(sideways / eye_distance, depth) * degrees;
        double pitch = std::numeric_limits<double>::quiet_NaN();
        if (mouth_y > 0) {
            const double height = nose_y / mouth_y - frontal_nose_height;
            // The eyes' distance doesn't change with the pitch, so the nose's offset over its depth is the sine.
            pitch = std::asin(std::clamp(height * mouth_y / eye_distance / depth, -1.0, 1.0)) * degrees;
        }
        return {yaw, pitch};
    }

    facedetector::facedetector(const int gpu) : impl(std::make_unique<impl::face_impl>(gpu)) {
    }

    facedetector::~facedetector() = default;

    bool facedetector::on_gpu() const {
        return impl->detector.on_gpu() && impl->extractor.on_gpu();
    }

    facedetector::facedetector(facedetector &&) noexcept = default;

    facedetector &facedetector::operator=(facedetector &&) noexcept = default;

    void facedetector::set_threshold(const double threshold) {
        impl->set_threshold(threshold);
    }

    void facedetector::set_max_faces(const int max_faces) {
        impl->set_max_faces(max_faces);
    }

    vector<face> facedetector::detect(const filesystem::path &image_path, const bool include_face_images) const {
        return impl->run(image_path.string(), include_face_images);
    }

    vector<face> facedetector::detect(const image::picture &input, const bool include_face_images) const {
        return impl->run(input, include_face_images);
    }

    image::picture facedetector::annotated() const {
        return impl->annotated();
    }

    vector<rect> facedetector::boxes() const {
        return impl->boxes();
    }

    vector<face_details> facedetector::details() const {
        return impl->details();
    }

    optional<size_t> facedetector::largest() const {
        const auto boxes = impl->boxes();
        optional<size_t> best;
        for (size_t i = 0; i < boxes.size(); ++i)
            if (!best || boxes[i].width() * boxes[i].height() > boxes[*best].width() * boxes[*best].height()) best = i;
        return best;
    }
} // namespace sc
