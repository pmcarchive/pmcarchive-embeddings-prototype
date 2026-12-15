require "fileutils"
require "minitest/autorun"
require "open3"
require "rbconfig"
require "tmpdir"
require_relative "../lib/build_fingerprint"

class EmbeddingsBuildFingerprintTest < Minitest::Test
  def setup
    @root = Dir.mktmpdir("embedding-fingerprint")
    write("_config.yml", "metadata: collection\n")
    write("embeddings/config-embeddings.yml", "output_dir: generated/search\n")
    write("_data/collection.csv", "objectid,display_template,object_location,title\n1,image,/images/one.jpg,One\n")
    write("images/one.jpg", "image bytes")
    EmbeddingsBuildFingerprint::ARTIFACTS.each { |name| write("generated/search/#{name}", "artifact #{name}") }
    @fingerprint = EmbeddingsBuildFingerprint.new(@root)
  end

  def teardown
    FileUtils.remove_entry(@root)
  end

  def test_missing_state_and_input_changes_require_a_build
    refute @fingerprint.current?
    @fingerprint.record!
    assert @fingerprint.current?

    write("unrelated.txt", "unrelated change")
    assert @fingerprint.current?
    write("_data/collection.csv", "objectid,display_template,object_location,title\n1,image,/images/one.jpg,Updated\n")
    refute @fingerprint.current?
    @fingerprint.record!
    assert @fingerprint.current?
    write("images/one.jpg", "changed image")
    refute @fingerprint.current?
  end

  def test_missing_local_image_becoming_available_requires_a_build
    File.delete(File.join(@root, "images/one.jpg"))
    @fingerprint.record!
    assert @fingerprint.current?
    write("images/one.jpg", "now available")
    refute @fingerprint.current?
  end

  def test_modified_or_missing_artifacts_require_a_build
    @fingerprint.record!
    state_path = File.join(@root, "generated/search/build-fingerprint.json")
    saved_state = File.read(state_path)
    write("generated/search/index.json", "changed artifact")
    refute @fingerprint.current?
    File.delete(File.join(@root, "generated/search/embeddings.bin"))
    refute @fingerprint.current?
    assert_raises(RuntimeError) { @fingerprint.record! }
    assert_equal saved_state, File.read(state_path)
  end

  def test_build_code_change_requires_a_build
    @fingerprint.record!
    write("embeddings/scripts/lib/object_loader.mjs", "updated code")
    refute @fingerprint.current?
  end

  def test_invalid_fingerprint_requires_a_build
    write("generated/search/build-fingerprint.json", "{")
    refute @fingerprint.current?
  end

  def test_rake_check_reports_state_and_manual_runs_force_rebuild
    source_root = File.expand_path("../../..", __dir__)
    FileUtils.mkdir_p(File.join(@root, "rakelib"))
    FileUtils.mkdir_p(File.join(@root, "embeddings/scripts/lib"))
    FileUtils.cp(File.join(source_root, "rakelib/build_embeddings.rake"), File.join(@root, "rakelib"))
    FileUtils.cp(File.join(source_root, "embeddings/scripts/lib/build_fingerprint.rb"), File.join(@root, "embeddings/scripts/lib"))
    write("Rakefile", "import 'rakelib/build_embeddings.rake'\n")
    output = File.join(@root, "github-output")

    run_rake("check_embeddings", output)
    assert_includes File.read(output), "should_build=true\n"
    assert_includes File.read(output), "output_dir=generated/search\n"
    run_rake("record_embeddings_build", output)
    File.write(output, "")
    run_rake("check_embeddings", output)
    assert_includes File.read(output), "should_build=false\n"
    File.write(output, "")
    run_rake("check_embeddings", output, "workflow_dispatch")
    assert_includes File.read(output), "should_build=true\n"
  end

  private

  def run_rake(task, output, event = "push")
    stdout, stderr, status = Open3.capture3(
      { "GITHUB_OUTPUT" => output, "GITHUB_EVENT_NAME" => event },
      RbConfig.ruby, "-S", "rake", task, chdir: @root
    )
    assert status.success?, "#{task} failed: #{stdout}\n#{stderr}"
  end

  def write(path, content)
    full_path = File.join(@root, path)
    FileUtils.mkdir_p(File.dirname(full_path))
    File.write(full_path, content)
  end
end
