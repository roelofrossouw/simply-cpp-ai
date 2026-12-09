#include <sc/core/sc.h>
#include <sc/ai/facedetector.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cmath>

using namespace std;
namespace fs = filesystem;

namespace {
    constexpr int MaxFiles = 10;
    constexpr size_t MaxFaces = 2;
    constexpr float MinFaceScore = 0.6f;
}

int main() {
    sc::timer sw;
    // boxes(): where the faces are in the image's own pixels. A photo with a face (the COCO samples), and a copy
    // of half its size: the boxes come out half as big, at half the place, whatever the detector's letterbox.
    {
        sc::ai::facedetector boxed;
        int checked = 0;
        for (const auto &file: fs::directory_iterator("resource/val2017")) {
            if (file.path().extension() != ".jpg") continue;
            const sc::image::picture photo{file.path().string()};
            const auto faces = boxed.detect(photo, false);
            const auto boxes = boxed.boxes();
            if (boxes.size() != faces.size()) {
                cout << "FAILED: " << boxes.size() << " boxes for " << faces.size() << " faces in " << file.path() << endl;
                return 1;
            }
            if (faces.empty()) continue;
            const auto size = photo.size();
            const auto &box = boxes.front();
            // Big enough to be found again at half the size (a face of 20 px or less may not be, and another is then)
            if (box.height() < 40) continue;
            if (box.left() < -box.width() / 2 || box.top() < -box.height() / 2 || box.right() > size.width() + box.width() / 2 ||
                box.bottom() > size.height() + box.height() / 2 || box.height() <= 0) {
                cout << "FAILED: a box outside its image: " << box.left() << "," << box.top() << " " << box.width() << "x" << box.height() << endl;
                return 1;
            }
            sc::image::picture half{photo};
            half.resize_to({size.width() / 2, 0});
            const auto half_faces = boxed.detect(half, false);
            const auto half_boxes = boxed.boxes();
            if (half_faces.empty()) continue; // too small to find at half the size
            // The same face in the copy: the box whose centre, doubled, is nearest this one's (with several people the
            // detector may give them in another order at another size)
            const auto centre = [](const sc::rect &r) { return std::pair{r.left() + r.width() / 2, r.top() + r.height() / 2}; };
            const auto [cx, cy] = centre(box);
            const sc::rect *same = nullptr;
            double nearest = 1e18;
            for (const auto &each: half_boxes) {
                const auto [hx, hy] = centre(each);
                const double distance = (2 * hx - cx) * (2 * hx - cx) + (2 * hy - cy) * (2 * hy - cy);
                if (distance < nearest) nearest = distance, same = &each;
            }
            if (nearest > box.height() * box.height()) continue; // not found again: the nearest is someone else
            const double ratio = same->height() / box.height();
            const double moved = same->left() / std::max(1.0, box.left());
            cout << file.path().filename().string() << ": face " << box.width() << "x" << box.height() << " at " << box.left() << ","
                 << box.top() << "; half: x" << ratio << endl;
            if (ratio < 0.4 || ratio > 0.6 || (box.left() > 20 && (moved < 0.4 || moved > 0.6))) {
                cout << "FAILED: the half-size copy's box isn't half as big (" << ratio << ") or at half the place (" << moved << ")" << endl;
                return 1;
            }
            ++checked;
        }
        cout << checked << " photos' boxes checked" << endl;
        if (checked == 0) {
            cout << "FAILED: no face found in resource/val2017 to check boxes() with" << endl;
            return 1;
        }
    }
    // details(): one for each face, matching boxes(); a frontal face's pose near 0, a mirrored copy's yaw the other way;
    // a blurred copy less sharp. head_pose() on the ArcFace template itself is frontal.
    {
        const std::array<sc::point, 5> frontal{{{38.2946, 51.6963}, {73.5318, 51.5014}, {56.0252, 71.7366}, {41.5493, 92.3655}, {70.7299, 92.2041}}};
        const auto [yaw, pitch] = sc::ai::head_pose(frontal);
        cout << "Template: yaw " << yaw << ", pitch " << pitch << endl;
        if (std::abs(yaw) > 2 || std::abs(pitch) > 2) {
            cout << "FAILED: the ArcFace template isn't frontal" << endl;
            return 1;
        }
        auto turned = frontal;
        turned[2] = {66, 71.7366}; // the nose 10 px to the right: turned about 30 degrees
        if (const auto [y, p] = sc::ai::head_pose(turned); y < 20 || y > 40) {
            cout << "FAILED: a nose 10 px to the right gives yaw " << y << endl;
            return 1;
        }
        sc::ai::facedetector detailed;
        int checked = 0;
        for (const auto &file: fs::directory_iterator("resource/val2017")) {
            if (file.path().extension() != ".jpg") continue;
            const sc::image::picture photo{file.path().string()};
            const auto faces = detailed.detect(photo, false);
            const auto details = detailed.details();
            const auto boxes = detailed.boxes();
            if (details.size() != faces.size()) {
                cout << "FAILED: " << details.size() << " details for " << faces.size() << " faces" << endl;
                return 1;
            }
            if (faces.empty()) continue;
            const auto largest = detailed.largest();
            if (!largest || *largest >= faces.size()) {
                cout << "FAILED: no largest face" << endl;
                return 1;
            }
            const auto &d = details[*largest];
            if (d.box.width() != boxes[*largest].width() || double(d.score) < 50 || d.sharpness <= 0) {
                cout << "FAILED: details don't match: score " << double(d.score) << ", sharpness " << d.sharpness << endl;
                return 1;
            }
            for (const auto &l: d.landmarks)
                if (l.x() < d.box.left() - d.box.width() || l.x() > d.box.right() + d.box.width()) {
                    cout << "FAILED: a landmark far outside its box" << endl;
                    return 1;
                }
            cout << file.path().filename().string() << ": " << d.box.width() << "x" << d.box.height() << " score " << double(d.score)
                 << " sharpness " << d.sharpness << " yaw " << d.yaw << " pitch " << d.pitch << (d.frontal() ? " frontal" : "") << endl;
            if (d.box.height() >= 60) {
                // Mirrored: the yaw turns round
                const auto original = cv::imread(file.path().string());
                cv::Mat flipped, smeared;
                cv::flip(original, flipped, 1);
                const auto mirrored_file = fs::temp_directory_path() / "sc-ai-facedet-mirrored.png";
                cv::imwrite(mirrored_file.string(), flipped);
                (void) detailed.detect(mirrored_file, false);
                fs::remove(mirrored_file);
                if (const auto m = detailed.largest(); m && std::abs(d.yaw) > 10) {
                    const double other = detailed.details()[*m].yaw;
                    if (other * d.yaw > 0) {
                        cout << "FAILED: the mirrored face's yaw (" << other << ") isn't the other way" << endl;
                        return 1;
                    }
                }
                // Blurred: less sharp
                cv::GaussianBlur(original, smeared, cv::Size{0, 0}, 3);
                const auto blurred_file = fs::temp_directory_path() / "sc-ai-facedet-blurred.png";
                cv::imwrite(blurred_file.string(), smeared);
                (void) detailed.detect(blurred_file, false);
                fs::remove(blurred_file);
                if (const auto b = detailed.largest(); b && detailed.details()[*b].sharpness >= d.sharpness) {
                    cout << "FAILED: a blurred copy isn't less sharp" << endl;
                    return 1;
                }
            }
            ++checked;
        }
        cout << checked << " photos' details checked" << endl;
        if (checked == 0) {
            cout << "FAILED: no face to check details() with" << endl;
            return 1;
        }
    }
    int counter{MaxFiles};
    sc::ai::facedetector fd;
    fd.set_threshold(MinFaceScore);
    fd.set_max_faces(MaxFaces);
    vector<pair<string, sc::ai::face> > feats;

    // Faces need real photographs: the private documents (resource/private/documents, kept out of
    // the repository). Without them there is nothing to detect.
    const fs::path documents{"resource/private/documents"};
    if (!fs::is_directory(documents)) {
        cout << "No private documents (" << documents.string() << "): skipped" << endl;
        return 0;
    }
    bool tested_image_input = false;
    for (const auto &img_file: fs::directory_iterator(documents)) {
        if (!img_file.is_regular_file()) continue;
        if (!counter--) break;
        sc::timer sw2;
        if (!tested_image_input) {
            const sc::image::picture input{img_file.path().string()};
            const auto in_memory_faces = fd.detect(input);
            if (in_memory_faces.size() > MaxFaces) return 1;
            tested_image_input = true;
        }
        auto detected_faces = fd.detect(img_file.path());
        if (!detected_faces.empty()) feats.emplace_back(img_file.path().filename(), detected_faces.front());
    }
    cout << "\n\nDetection run: " << sw << endl;
    sw.reset();
    cout << "Comparing " << feats.size() << " x " << feats.size() << " = " << feats.size() * feats.size() << "\n";
    for (const auto &[n1, f1]: feats) {
        for (const auto &[n2, f2]: feats) {
            if (n1 >= n2) continue;
            auto sim = f1 ^ f2;
            if (sim >= 40) {
                cout << static_cast<string>(sim) << " -> " << n1 << " vs " << n2;
                if (sim < 60) cout << "????";
                cout << endl;
                // const auto matched_faces = sc::image::picture::side_by_side(*f1.face_image(), *f2.face_image());
            }
        }
    }
    cout << "\n\nComparison run: " << sw << endl;
    return 0;
}
