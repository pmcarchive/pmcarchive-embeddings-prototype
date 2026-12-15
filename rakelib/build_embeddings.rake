require "fileutils"
require "shellwords"
require "yaml"
require_relative "../embeddings/scripts/lib/build_fingerprint"

PROJECT_ROOT = File.expand_path("..", __dir__)
EMBEDDINGS_CONFIG = File.join(PROJECT_ROOT, "embeddings", "config-embeddings.yml")
SCRIPTS_DIR = File.join(PROJECT_ROOT, "embeddings", "scripts")
DATA_DIR = File.join(PROJECT_ROOT, "assets", "embeddings", "data")
DEFAULT_OBJECTS_CACHE_DIR = File.join("embeddings", "scripts", ".cache", "images")
NODE_MODULES = File.join(SCRIPTS_DIR, "node_modules")
MIN_NODE_MAJOR = 18


def objects_cache_dir
  configured = nil
  if File.exist?(EMBEDDINGS_CONFIG)
    yaml = YAML.safe_load(File.read(EMBEDDINGS_CONFIG)) || {}
    configured = yaml["objects_cache_dir"]
  end
  rel = (configured && !configured.to_s.strip.empty?) ? configured.to_s.strip : DEFAULT_OBJECTS_CACHE_DIR
  File.expand_path(rel, PROJECT_ROOT)
end


# Cross-platform executable lookup (command -v is POSIX-only).
def find_executable(name)
  extensions = Gem.win_platform? ? %w[.exe .cmd .bat] : [""]
  ENV.fetch("PATH", "").split(File::PATH_SEPARATOR).each do |dir|
    extensions.each do |ext|
      candidate = File.join(dir, "#{name}#{ext}")
      return candidate if File.file?(candidate) && File.executable?(candidate)
    end
  end
  nil
end


def node_version(node_cmd)
  version = `#{Shellwords.escape(node_cmd)} --version`.strip
  version[/\d+/]&.to_i
rescue StandardError
  nil
end


def find_node!
  node_cmd = find_executable("node")
  unless node_cmd
    abort(
      "Node.js #{MIN_NODE_MAJOR}+ is required to build embeddings.\n" \
      "Install the LTS release from https://nodejs.org/ then run `rake setup` again."
    )
  end

  major = node_version(node_cmd)
  if major.nil? || major < MIN_NODE_MAJOR
    abort(
      "Node.js #{MIN_NODE_MAJOR}+ is required (found #{major || 'unknown'}).\n" \
      "Install the LTS release from https://nodejs.org/ then run `rake setup` again."
    )
  end

  node_cmd
end


# Prefer pnpm when its lockfile is present (this repo ships pnpm-lock.yaml);
# fall back to npm, which comes bundled with Node.
def find_package_manager!
  if File.exist?(File.join(SCRIPTS_DIR, "pnpm-lock.yaml")) && find_executable("pnpm")
    return "pnpm"
  end
  return "npm" if find_executable("npm")
  return "pnpm" if find_executable("pnpm")

  abort(
    "Neither npm nor pnpm was found on PATH.\n" \
    "npm is bundled with Node.js: https://nodejs.org/"
  )
end


desc "Check Node.js and install JavaScript dependencies"
task :setup_embeddings do
  find_node!
  package_manager = find_package_manager!

  puts "Installing JavaScript dependencies with #{package_manager} ..."
  Dir.chdir(SCRIPTS_DIR) do
    sh("#{package_manager} install")
  end

  puts "Setup complete."
end


desc "Prefetch remote object_location images into local cache (pass [force] to re-download)"
task :fetch_objects, [:mode] do |_t, args|
  Rake::Task[:setup_embeddings].invoke unless File.directory?(NODE_MODULES)

  node_cmd = find_node!
  fetch_script = File.join(SCRIPTS_DIR, "fetch_objects.mjs")
  abort("Missing fetch script: #{fetch_script}") unless File.exist?(fetch_script)

  mode = (args[:mode] || "").to_s.strip.downcase
  extra_flags = %w[force refresh].include?(mode) ? " --force" : ""

  Dir.chdir(SCRIPTS_DIR) do
    sh("#{Shellwords.escape(node_cmd)} fetch_objects.mjs#{extra_flags}")
  end
end


desc "Generate embedding artifacts for browser search (auto-fetches missing remote images)"
task :build_embeddings do
  Rake::Task[:setup_embeddings].invoke unless File.directory?(NODE_MODULES)

  node_cmd = find_node!
  build_script = File.join(SCRIPTS_DIR, "build_embeddings.mjs")
  abort("Missing build script: #{build_script}") unless File.exist?(build_script)

  puts "Running preprocessing (first run downloads remote objects and model weights) ..."
  Dir.chdir(SCRIPTS_DIR) do
    sh("#{Shellwords.escape(node_cmd)} build_embeddings.mjs")
  end

  puts "Embedding build complete."
end


desc "Check whether embedding inputs or generated artifacts have changed"
task :check_embeddings do
  fingerprint = EmbeddingsBuildFingerprint.new(PROJECT_ROOT)
  rebuild = ENV["GITHUB_EVENT_NAME"] == "workflow_dispatch" || !fingerprint.current?
  puts(rebuild ? "Embedding rebuild required." : "Embedding artifacts are up to date.")
  if ENV["GITHUB_OUTPUT"]
    File.open(ENV["GITHUB_OUTPUT"], "a") do |file|
      file.puts "should_build=#{rebuild}"
      file.puts "output_dir=#{fingerprint.output_dir}"
    end
  end
end


desc "Record inputs and artifacts after a successful embedding build"
task :record_embeddings_build do
  EmbeddingsBuildFingerprint.new(PROJECT_ROOT).record!
end


desc "Remove generated data artifacts"
task :clean_data do
  artifacts = %w[manifest.json embeddings.bin index.json build-info.json preprocess.log]
    .map { |name| File.join(DATA_DIR, name) }

  existing = artifacts.select { |path| File.exist?(path) }
  if existing.empty?
    puts "No generated artifacts found in #{DATA_DIR}."
  else
    FileUtils.rm_f(existing)
    puts "Removed #{existing.length} generated artifact(s)."
  end
end


desc "Remove cached remote object images"
task :clean_cache do
  cache_dir = objects_cache_dir
  if Dir.exist?(cache_dir)
    FileUtils.rm_rf(cache_dir)
    puts "Removed cached remote images directory: #{cache_dir}"
  else
    puts "No cached remote images found at #{cache_dir}."
  end
end
