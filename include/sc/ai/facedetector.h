#pragma once
#include <array>
#include <optional>
#include <memory>
#include <string>
#include <filesystem>
#include <vector>
#include <sc/ai/face.h>
#include <sc/geometry/percent.h>
#include <sc/geometry/point.h>
#include <sc/geometry/rect.h>

namespace sc::image {
    class picture;
    class video;
}

namespace sc::ai {

    namespace impl {
        class face_impl;
    }

    /// How a face detect() found looks: how big, how sure the detector is, how sharp and how turned. For
    /// deciding how far one picture of a face can be trusted (a small, blurred or side-on face gives
    /// features that match others less well). Coordinates are in the image's own pixels.
    struct face_details {
        rect box;                        // where the face is
        percent score;                   // the detector's confidence
        std::array<point, 5> landmarks;  // the eyes, the nose tip and the mouth's corners, as the image shows them (left to right)
        double sharpness = 0;            // the variance of the Laplacian on the aligned 112 x 112 grey face: under about 50 blurred
        double yaw = 0;                  // degrees, estimated from the landmarks: 0 facing the camera, plus with the nose to the image's right
        double pitch = 0;                // degrees, the same way: plus with the nose low (head down), minus with it high

        /// Facing the camera: yaw and pitch both within this many degrees.
        [[nodiscard]] bool frontal(double within = 25) const;
    };

    /// The yaw and pitch (degrees) the five landmarks (eyes, nose, mouth corners) suggest, as in
    /// face_details. The roll (a head tilted sideways) is taken out first. A rough estimate from
    /// the nose's place between the eyes and the mouth: good to tell frontal from half or full profile.
    [[nodiscard]] std::pair<double, double> head_pose(const std::array<point, 5> &landmarks);

    class facedetector {
    public:
        /// gpu: the CUDA device to run on, from 0 (see onnx::gpus()), or onnx::cpu for the CPU.
        explicit facedetector(int gpu = 0);

        ~facedetector();

        facedetector(facedetector &&) noexcept;

        facedetector &operator=(facedetector &&) noexcept;

        void set_threshold(double threshold);

        /// Whether its models run on a GPU (CUDA, or CoreML) rather than the CPU.
        [[nodiscard]] bool on_gpu() const;

        void set_max_faces(int max_faces);

        [[nodiscard]] std::vector<face> detect(const std::filesystem::path &image_path,
                                                bool include_face_images = true) const;

        [[nodiscard]] std::vector<face> detect(const image::picture &input, bool include_face_images = true) const;

        /// The faces found, boxed with their landmarks, on a copy of the image read last: to save or draw on.
        [[nodiscard]] image::picture annotated() const;

        /// Where the faces the last detect() found are, in its image's own pixels (not the detector's
        /// letterboxed copy), in the order detect() gave them: e.g. to tell a portrait from a face
        /// far away by its height. None before a detect().
        [[nodiscard]] std::vector<rect> boxes() const;

        /// What the last detect() saw of each face, in the order detect() gave them (as boxes()). None
        /// before a detect().
        [[nodiscard]] std::vector<face_details> details() const;

        /// The biggest face of the last detect() (by box area), as an index into its faces; none
        /// when it found none.
        [[nodiscard]] std::optional<std::size_t> largest() const;

    private:
        std::unique_ptr<impl::face_impl> impl;
    };
} // sc
