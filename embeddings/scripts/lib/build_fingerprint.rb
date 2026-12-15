require "csv"
require "digest"
require "json"
require "pathname"
require "yaml"

class EmbeddingsBuildFingerprint
  ARTIFACTS = %w[manifest.json embeddings.bin index.json build-info.json preprocess.log].freeze
  STATE_FILE = "build-fingerprint.json"

  def initialize(root)
    @root = File.expand_path(root)
    @collection_config = YAML.safe_load_file(File.join(@root, "_config.yml"))
    @embeddings_config = YAML.safe_load_file(File.join(@root, "embeddings/config-embeddings.yml"))
    metadata = @collection_config.fetch("metadata").to_s.strip
    raise "Missing metadata in _config.yml" if metadata.empty?

    @metadata_path = File.join(@root, "_data", "#{metadata}.csv")
    output = @embeddings_config.fetch("output_dir", "assets/embeddings/data")
    @output_dir = Pathname.new(output).cleanpath.to_s
    if Pathname.new(@output_dir).absolute? || @output_dir == "." ||
       @output_dir == ".." || @output_dir.start_with?("../") || @output_dir.match?(/[\r\n]/)
      raise "Embedding output_dir must be a directory inside the repository"
    end
  end

  attr_reader :output_dir

  def current?
    path = File.join(@root, @output_dir, STATE_FILE)
    unless File.file?(path)
      puts "No embedding build fingerprint found; rebuilding."
      return false
    end

    begin
      saved = JSON.parse(File.read(path))
    rescue JSON::ParserError => e
      warn "Invalid embedding build fingerprint: #{e.message}; rebuilding."
      return false
    end
    current = snapshot
    current["artifacts"].values.none?(&:nil?) && saved == current
  end

  def record!
    state = snapshot
    missing = state["artifacts"].select { |_name, hash| hash.nil? }.keys
    raise "Cannot record embedding build: missing or empty artifacts: #{missing.join(', ')}" unless missing.empty?

    path = File.join(@root, @output_dir, STATE_FILE)
    File.write(path, "#{JSON.pretty_generate(state)}\n")
    puts "Recorded embedding build fingerprint in #{path}."
  end

  private

  def snapshot
    paths = [
      "_config.yml", "embeddings/config-embeddings.yml", "Gemfile", "Rakefile",
      "rakelib/build_embeddings.rake", "assets/embeddings/embedding-core.mjs",
      "embeddings/scripts/build_embeddings.mjs", "embeddings/scripts/package.json",
      "embeddings/scripts/pnpm-lock.yaml", "embeddings/scripts/pnpm-workspace.yaml"
    ].map { |path| File.join(@root, path) }
    paths.concat(Dir.glob(File.join(@root, "embeddings/scripts/lib/**/*.{mjs,rb}")))
    paths.concat(Dir.glob(File.join(@root, "embeddings/scripts/schemas/*.json")))
    paths << @metadata_path

    table = CSV.read(@metadata_path, headers: true, encoding: "bom|utf-8")
    unless table.headers && %w[display_template object_location].all? { |column| table.headers.include?(column) }
      raise "Metadata CSV must include display_template and object_location"
    end
    table.each do |row|
      next unless row["display_template"].to_s.strip.downcase == "image"
      location = row["object_location"].to_s.strip
      next unless location.start_with?("/")
      paths << File.expand_path(location.sub(%r{\A/+}, ""), @root)
    end

    inputs = paths.uniq.sort.to_h { |path| [relative_path(path), file_hash(path)] }
    artifacts = ARTIFACTS.to_h do |name|
      [name, file_hash(File.join(@root, @output_dir, name), nonempty: true)]
    end
    { "version" => 1, "inputs" => Digest::SHA256.hexdigest(JSON.generate(inputs)), "artifacts" => artifacts }
  end

  def relative_path(path)
    Pathname.new(path).relative_path_from(Pathname.new(@root)).to_s
  end

  def file_hash(path, nonempty: false)
    return nil unless File.file?(path)
    return nil if nonempty && File.zero?(path)

    Digest::SHA256.file(path).hexdigest
  end
end
