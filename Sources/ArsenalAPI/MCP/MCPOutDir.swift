// SPDX-License-Identifier: MIT
import Foundation
import ArsenalCore

/// `out_dir` on arsenal_run: a folder of the agent's own where Arsenal also puts a copy of the result. The runner
/// still writes only into its job folder (Arsenal manages that); after the run the result files are copied, never
/// moved, and the result text names each copy. Agents pass it both as a top-level argument and inside `input`,
/// so both are accepted.
enum MCPOutDir {
    /// Takes `out_dir` from the arguments or from `input` (lifting it out of `input` so it never reaches the operation's
    /// schema check) and returns the absolute folder, or nil when neither names one.
    static func take(_ body: JSONObject, input: inout JSONObject) throws -> URL? {
        let top = body["out_dir"], nested = input.removeValue(forKey: "out_dir")
        let values = [top, nested].compactMap { $0 }.filter { $0 != .null }
        guard !values.isEmpty else { return nil }
        let paths = try values.map { value -> String in
            guard let text = value.string?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else {
                throw MCPFailure(.invalidInput, "Not run: out_dir must be an absolute folder path.")
            }
            return text
        }
        let urls = try paths.map(resolve)
        if urls.count == 2, urls[0].path != urls[1].path {
            throw MCPFailure(.invalidInput, "Not run: out_dir was given twice with different folders (\(urls[0].path) and \(urls[1].path)); pass one.")
        }
        return urls[0]
    }

    static func resolve(_ text: String) throws -> URL {
        var path = text
        if path == "~" || path.hasPrefix("~/") { path = FileManager.default.homeDirectoryForCurrentUser.path + path.dropFirst(1) }
        guard path.hasPrefix("/") else { throw MCPFailure(.invalidInput, "Not run: out_dir must be an absolute folder path; got \"\(text)\".") }
        return URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
    }

    /// Creates the folder before the model runs, so a bad folder fails fast instead of after minutes of work.
    static func prepare(_ folder: URL) throws {
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: folder.path, isDirectory: &isDirectory) {
            guard isDirectory.boolValue else { throw MCPFailure(.invalidInput, "Not run: out_dir \(folder.path) is a file, not a folder.") }
            return
        }
        do { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true) } catch {
            throw MCPFailure(.invalidInput, "Not run: could not create out_dir \(folder.path): \(error.localizedDescription)")
        }
    }

    /// The files a rendered result consists of: its files, or for a text result the saved output.txt/output.json.
    static func resultFiles(_ rendered: MCPRendered, directory: URL) -> [URL] {
        let files = (rendered.json["files"]?.array ?? []).compactMap { $0["path"]?.string }.map { URL(fileURLWithPath: $0) }
        if !files.isEmpty { return files }
        return ["output.txt", "output.json"].map { directory.appendingPathComponent($0) }.filter { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// Copies each file into `folder`, never overwriting: a taken name gets " 2", " 3"… before its extension.
    /// Returns the copies' paths, or a failure line; a failed copy never fails the run (the job folder keeps the result).
    static func copy(_ files: [URL], to folder: URL) -> (copied: [String], failure: String?) {
        var copied: [String] = []
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for file in files {
                let target = freeName(file.lastPathComponent, in: folder)
                try FileManager.default.copyItem(at: file, to: target)
                copied.append(target.path)
            }
            return (copied, nil)
        } catch {
            return (copied, "Not copied to \(folder.path): \(error.localizedDescription) The result stays at the paths above.")
        }
    }

    static func freeName(_ name: String, in folder: URL) -> URL {
        let first = folder.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: first.path) else { return first }
        let ext = (name as NSString).pathExtension, stem = (name as NSString).deletingPathExtension
        var index = 2
        while true {
            let candidate = folder.appendingPathComponent(ext.isEmpty ? "\(stem) \(index)" : "\(stem) \(index).\(ext)")
            if !FileManager.default.fileExists(atPath: candidate.path) { return candidate }
            index += 1
        }
    }

    /// Adds the copies to the result: one line naming each copy, and `copied` in the JSON form.
    /// A run with no result file (a text run that saved neither output.txt nor output.json) says so instead of
    /// staying silent about the folder it was given.
    static func apply(_ rendered: inout MCPRendered, text: inout String, directory: URL, folder: URL) {
        let files = resultFiles(rendered, directory: directory)
        guard !files.isEmpty else {
            text += "\nNothing to copy to \(folder.path): the run produced no result file."
            rendered.json["copied"] = .array([])
            return
        }
        let (copied, failure) = copy(files, to: folder)
        if !copied.isEmpty { text += "\nCopied to \(folder.path): " + copied.joined(separator: ", ") }
        if let failure { text += "\n" + failure }
        rendered.json["copied"] = .array(copied.map(JSONValue.string))
    }
}
