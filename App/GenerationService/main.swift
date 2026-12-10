// SPDX-License-Identifier: Apache-2.0
// The generator helper: an XPC service embedded in Reel Studio.app. All MLX work runs here, so the app stays
// responsive and an out-of-memory kill only stops the current job.

import Foundation
import GenerationServer

let buildID = Bundle.main.object(forInfoDictionaryKey: "ReelStudioBuildID") as? String ?? "dev"
let delegate = GenerationListenerDelegate(buildID: buildID)
let listener = NSXPCListener.service()
listener.delegate = delegate
listener.resume()  // does not return
