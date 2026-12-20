import Foundation
import Vision
import CoreGraphics
import ImageIO
import simd

struct Joint3DOut: Codable {
    let x3: Float
    let y3: Float
    let z3: Float
    let u2: Float   // normalized 0..1 from left
    let v2: Float   // normalized 0..1 from top
}

struct Joint2DOut: Codable {
    let u2: Float
    let v2: Float
    let conf: Float
}

struct CropInput: Codable {
    let id: String
    let path: String
    let crop: [Int]? // [x0, y0, x1, y1] in pixels, optional
}

struct PoseOutput: Codable {
    let id: String
    let width: Int
    let height: Int
    let pose3d: [String: Joint3DOut]?
    let bodyHeight3d: Float?
    let poses2d: [[String: Joint2DOut]]
}

func loadCGImage(path: String, crop: [Int]?) -> (CGImage, Int, Int)? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let fullImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return nil
    }
    if let c = crop, c.count == 4 {
        let x0 = max(0, min(fullImg.width - 1, c[0]))
        let y0 = max(0, min(fullImg.height - 1, c[1]))
        let x1 = max(x0 + 1, min(fullImg.width, c[2]))
        let y1 = max(y0 + 1, min(fullImg.height, c[3]))
        let rect = CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
        if let cropped = fullImg.cropping(to: rect) {
            return (cropped, cropped.width, cropped.height)
        }
    }
    return (fullImg, fullImg.width, fullImg.height)
}

func extractPose(item: CropInput) -> PoseOutput {
    guard let (cgImg, w, h) = loadCGImage(path: item.path, crop: item.crop) else {
        return PoseOutput(id: item.id, width: 0, height: 0, pose3d: nil, bodyHeight3d: nil, poses2d: [])
    }

    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    let req3d = VNDetectHumanBodyPose3DRequest()
    let req2d = VNDetectHumanBodyPoseRequest()

    try? handler.perform([req3d, req2d])

    var pose3dMap: [String: Joint3DOut]? = nil
    var bodyH3d: Float? = nil

    if let obs3d = req3d.results?.first {
        bodyH3d = obs3d.bodyHeight
        // Transform body-centered 3D joints into TRUE CAMERA SPACE using inverse(cameraOriginMatrix)
        // so that (x3, y3) are parallel to the image plane and z3 is true depth along camera optical axis!
        let camFromBody = simd_inverse(obs3d.cameraOriginMatrix)
        let jointNames3d: [(String, VNHumanBodyPose3DObservation.JointName)] = [
            ("top_head", .topHead),
            ("center_head", .centerHead),
            ("center_shoulder", .centerShoulder),
            ("spine", .spine),
            ("root", .root),
            ("left_shoulder", .leftShoulder),
            ("right_shoulder", .rightShoulder),
            ("left_hip", .leftHip),
            ("right_hip", .rightHip),
            ("left_knee", .leftKnee),
            ("right_knee", .rightKnee),
            ("left_ankle", .leftAnkle),
            ("right_ankle", .rightAnkle),
            ("left_elbow", .leftElbow),
            ("right_elbow", .rightElbow),
            ("left_wrist", .leftWrist),
            ("right_wrist", .rightWrist),
        ]
        var dict: [String: Joint3DOut] = [:]
        for (name, jn) in jointNames3d {
            if let pt3 = try? obs3d.recognizedPoint(jn),
               let pt2 = try? obs3d.pointInImage(jn) {
                let pBody = pt3.position.columns.3
                let pCam = camFromBody * pBody
                dict[name] = Joint3DOut(
                    x3: pCam.x,
                    y3: pCam.y,
                    z3: pCam.z,
                    u2: Float(pt2.x),
                    v2: Float(1.0 - pt2.y)
                )
            }
        }
        if !dict.isEmpty {
            pose3dMap = dict
        }
    }

    let jointNames2d: [(String, VNHumanBodyPoseObservation.JointName)] = [
        ("nose", .nose),
        ("left_eye", .leftEye),
        ("right_eye", .rightEye),
        ("neck", .neck),
        ("left_shoulder", .leftShoulder),
        ("right_shoulder", .rightShoulder),
        ("root", .root),
        ("left_hip", .leftHip),
        ("right_hip", .rightHip),
        ("left_knee", .leftKnee),
        ("right_knee", .rightKnee),
        ("left_ankle", .leftAnkle),
        ("right_ankle", .rightAnkle),
    ]

    var poses2dList: [[String: Joint2DOut]] = []
    for obs2d in (req2d.results ?? []) {
        var d2: [String: Joint2DOut] = [:]
        for (name, jn) in jointNames2d {
            if let pt = try? obs2d.recognizedPoint(jn), pt.confidence >= 0.15 {
                d2[name] = Joint2DOut(
                    u2: Float(pt.location.x),
                    v2: Float(1.0 - pt.location.y),
                    conf: pt.confidence
                )
            }
        }
        if !d2.isEmpty {
            poses2dList.append(d2)
        }
    }

    return PoseOutput(id: item.id, width: w, height: h, pose3d: pose3dMap, bodyHeight3d: bodyH3d, poses2d: poses2dList)
}

// Usage: pose3d <input_json_path> <output_json_path>
let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: pose3d <input.json> <output.json>\n", stderr)
    exit(1)
}
let inData = try Data(contentsOf: URL(fileURLWithPath: args[1]))
let inputs = try JSONDecoder().decode([CropInput].self, from: inData)
let outputs = inputs.map { extractPose(item: $0) }
let outData = try JSONEncoder().encode(outputs)
try outData.write(to: URL(fileURLWithPath: args[2]))
