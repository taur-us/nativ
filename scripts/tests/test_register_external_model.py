"""Coverage for making an externally served model selectable in Nativ."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "register_external_model",
    Path(__file__).parents[1] / "register_external_model.py",
)
register = importlib.util.module_from_spec(spec)
spec.loader.exec_module(register)

MODEL_ID = "local/Example-Model"
BASE_URL = "http://127.0.0.1:8091/v1"
KNOWN_TYPE = "qwen3_5_moe"
UNKNOWN_TYPE = "qwen4_moe"
DOWNLOAD_FILES = (".gitattributes", "chat_template.jinja", "tokenizer.json")


class RegisterExternalModelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.hub = self.root / "hub"
        self.model_dir = self.root / "model"
        self.engines = self.root / "remote-engines.json"
        self.manifest = self.root / "model-capabilities.json"
        self.model_dir.mkdir()
        self.write_manifest()
        self.write_model(KNOWN_TYPE)

    def write_manifest(self, model_types=None, aliases=None, generation=None):
        model_types = model_types or [KNOWN_TYPE, "llama", "cohere2_moe", "encoder_only"]
        aliases = aliases if aliases is not None else {"cohere2moe": "cohere2_moe"}
        generation = generation or [KNOWN_TYPE, "llama", "cohere2_moe"]
        self.manifest.write_text(json.dumps({
            "capabilities": {"language": {
                "model_types": model_types,
                "aliases": aliases,
                "generation_model_types": generation,
            }},
            "package_versions": {"mlx-vlm": "1.0", "mlx-audio": "1.0"},
            "schema_version": 1,
        }), encoding="utf-8")

    def write_model(self, model_type):
        self.model_dir.joinpath("config.json").write_text(json.dumps({
            "model_type": model_type,
            "text_config": {"model_type": UNKNOWN_TYPE},
            "hidden_size": 2048,
        }), encoding="utf-8")
        for name in DOWNLOAD_FILES:
            (self.model_dir / name).write_text(f"{name}\n", encoding="utf-8")
        (self.model_dir / "weights.safetensors.ok").write_text("", encoding="utf-8")
        (self.model_dir / "fetch.log").write_text("downloaded\n", encoding="utf-8")
        (self.model_dir / "extras").mkdir(exist_ok=True)
        (self.model_dir / "extras" / "note.txt").write_text("extra\n", encoding="utf-8")

    def add_arguments(self, **overrides):
        options = {
            "id": MODEL_ID,
            "model_dir": self.model_dir,
            "base_url": BASE_URL,
            "hub_cache": self.hub,
            "engines": self.engines,
            "manifest": self.manifest,
        }
        options.update(overrides)
        return self.command_arguments("add", options, required=(
            "id", "model_dir", "base_url", "hub_cache", "engines", "manifest",
        ))

    def remove_arguments(self, **overrides):
        options = {
            "id": MODEL_ID,
            "hub_cache": self.hub,
            "engines": self.engines,
        }
        options.update(overrides)
        return self.command_arguments("remove", options, required=("id",))

    @staticmethod
    def command_arguments(command, options, required):
        arguments = [command]
        for name, value in options.items():
            flag = "--" + name.replace("_", "-")
            if value is True:
                arguments.append(flag)
            elif value is not None and value is not False:
                arguments.extend((flag, str(value)))
        return arguments

    def run_cli(self, arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = register.main(arguments)
        return code, output.getvalue(), errors.getvalue()

    def run_add(self, **overrides):
        return self.run_cli(self.add_arguments(**overrides))

    def run_remove(self, **overrides):
        return self.run_cli(self.remove_arguments(**overrides))

    @property
    def hub_folder(self):
        return self.hub / "models--local--Example-Model"

    @property
    def snapshot(self):
        return self.hub_folder / "snapshots" / register.REVISION

    def assert_snapshot_link(self):
        self.assertTrue(self.snapshot.is_symlink())
        self.assertEqual(Path(os.readlink(self.snapshot)), self.model_dir)

    def read_engines(self):
        return json.loads(self.engines.read_text(encoding="utf-8"))

    def backups(self):
        return sorted(self.engines.parent.glob(self.engines.name + ".bak-*"))

    def test_known_type_gets_a_single_snapshot_link_and_no_config_copy(self):
        code, _, errors = self.run_add()

        self.assertEqual(code, 0, errors)
        self.assert_snapshot_link()
        self.assertEqual(
            (self.snapshot / "config.json").read_text(encoding="utf-8"),
            (self.model_dir / "config.json").read_text(encoding="utf-8"),
        )
        self.assertEqual(
            (self.hub_folder / "refs" / "main").read_text(encoding="utf-8").strip(),
            register.REVISION,
        )
        self.assertEqual(self.read_engines(), {MODEL_ID: {"base_url": BASE_URL, "model": MODEL_ID}})

    def test_alias_resolves_to_a_generation_type_and_counts_as_known(self):
        self.write_model("cohere2moe")

        code, _, errors = self.run_add()

        self.assertEqual(code, 0, errors)
        self.assert_snapshot_link()

    def test_type_listed_but_not_as_generation_counts_as_unknown(self):
        self.write_model("encoder_only")

        code, _, errors = self.run_add()

        self.assertNotEqual(code, 0)
        self.assertIn("unknown to the bundled runtime", errors)
        self.assertFalse(self.hub_folder.exists())

    def test_unknown_type_without_present_as_is_refused_and_writes_nothing(self):
        self.write_model(UNKNOWN_TYPE)
        self.engines.write_text(json.dumps({
            "other/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "other/Model"},
        }), encoding="utf-8")
        original = self.engines.read_bytes()

        code, _, errors = self.run_add()

        self.assertNotEqual(code, 0)
        self.assertIn("--present-as", errors)
        self.assertFalse(self.hub.exists())
        self.assertEqual(self.engines.read_bytes(), original)
        self.assertEqual(self.backups(), [])

    def test_unknown_type_with_present_as_builds_linked_snapshot(self):
        self.write_model(UNKNOWN_TYPE)
        original_config = self.model_dir.joinpath("config.json").read_bytes()

        code, _, errors = self.run_add(present_as=KNOWN_TYPE)

        self.assertEqual(code, 0, errors)
        self.assertFalse(self.snapshot.is_symlink())
        self.assertTrue(self.snapshot.is_dir())
        for name in DOWNLOAD_FILES + ("extras",):
            self.assertTrue((self.snapshot / name).is_symlink(), name)
            self.assertEqual(
                Path(os.readlink(self.snapshot / name)), self.model_dir / name
            )
        self.assertFalse((self.snapshot / "weights.safetensors.ok").exists())
        self.assertFalse((self.snapshot / "fetch.log").exists())
        presented = json.loads((self.snapshot / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(presented["model_type"], KNOWN_TYPE)
        self.assertEqual(presented["text_config"]["model_type"], UNKNOWN_TYPE)
        self.assertEqual(
            self.model_dir.joinpath("config.json").read_bytes(), original_config
        )
        self.assertEqual(self.read_engines(), {MODEL_ID: {"base_url": BASE_URL, "model": MODEL_ID}})

    def test_present_as_type_must_pass_the_same_rule(self):
        self.write_model(UNKNOWN_TYPE)

        code, _, errors = self.run_add(present_as="encoder_only")

        self.assertNotEqual(code, 0)
        self.assertIn("not a text-generation type", errors)
        self.assertFalse(self.hub.exists())
        self.assertFalse(self.engines.exists())

    def test_existing_hub_folder_is_refused_without_replace_and_rebuilt_with_it(self):
        code, _, errors = self.run_add()
        self.assertEqual(code, 0, errors)
        self.snapshot.unlink()
        self.snapshot.mkdir()
        (self.snapshot / "sentinel.txt").write_text("old\n", encoding="utf-8")

        refused, _, errors = self.run_add()
        self.assertNotEqual(refused, 0)
        self.assertIn("--replace", errors)
        self.assertTrue((self.snapshot / "sentinel.txt").exists())

        rebuilt, _, errors = self.run_add(replace=True)
        self.assertEqual(rebuilt, 0, errors)
        self.assert_snapshot_link()

    def test_engines_file_keeps_other_entries_in_order_and_adds_new_entry_first(self):
        original_entries = {
            "z/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "z"},
            "a/Model": {"base_url": "http://127.0.0.1:8093/v1", "model": "a"},
        }
        self.engines.write_text(json.dumps(original_entries), encoding="utf-8")

        code, _, errors = self.run_add(
            served_model="engine-model", api_key="secret"
        )

        self.assertEqual(code, 0, errors)
        engines = self.read_engines()
        self.assertEqual(list(engines), [MODEL_ID, "z/Model", "a/Model"])
        self.assertEqual(engines[MODEL_ID], {
            "base_url": BASE_URL, "model": "engine-model", "api_key": "secret",
        })
        self.assertEqual(engines["z/Model"], original_entries["z/Model"])
        self.assertEqual(engines["a/Model"], original_entries["a/Model"])
        self.assertEqual(len(self.backups()), 1)
        self.assertEqual(
            json.loads(self.backups()[0].read_text(encoding="utf-8")), original_entries
        )

    def test_existing_engine_entry_is_updated_where_it_is(self):
        self.engines.write_text(json.dumps({
            "z/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "z"},
            MODEL_ID: {"base_url": "http://old/v1", "model": "old"},
            "a/Model": {"base_url": "http://127.0.0.1:8093/v1", "model": "a"},
        }), encoding="utf-8")

        code, _, errors = self.run_add(served_model="engine-model", api_key="secret")

        self.assertEqual(code, 0, errors)
        engines = self.read_engines()
        self.assertEqual(list(engines), ["z/Model", MODEL_ID, "a/Model"])
        self.assertEqual(engines[MODEL_ID], {
            "base_url": BASE_URL, "model": "engine-model", "api_key": "secret",
        })
        self.assertEqual(engines["a/Model"]["model"], "a")
        self.assertEqual(len(self.backups()), 1)

    def test_engines_file_that_is_not_a_json_object_is_refused(self):
        self.engines.write_text("[]", encoding="utf-8")

        code, _, errors = self.run_add()

        self.assertNotEqual(code, 0)
        self.assertIn("not a JSON object", errors)
        self.assertFalse(self.hub.exists())
        self.assertEqual(self.engines.read_text(encoding="utf-8"), "[]")
        self.assertEqual(self.backups(), [])

    def test_dry_run_writes_nothing(self):
        self.engines.write_text(json.dumps({
            "other/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "other/Model"},
        }), encoding="utf-8")
        original = self.engines.read_bytes()

        code, output, errors = self.run_add(dry_run=True)

        self.assertEqual(code, 0, errors)
        self.assertIn("Dry run", output)
        self.assertFalse(self.hub.exists())
        self.assertEqual(self.engines.read_bytes(), original)
        self.assertEqual(self.backups(), [])

    def test_remove_deletes_hub_folder_and_entry_but_not_the_model_folder(self):
        self.engines.write_text(json.dumps({
            "other/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "other/Model"},
        }), encoding="utf-8")
        code, _, errors = self.run_add()
        self.assertEqual(code, 0, errors)
        original_files = sorted(
            str(path.relative_to(self.model_dir)) for path in self.model_dir.rglob("*")
        )
        original_config = self.model_dir.joinpath("config.json").read_bytes()

        code, _, errors = self.run_remove()

        self.assertEqual(code, 0, errors)
        self.assertFalse(self.hub_folder.exists())
        self.assertEqual(self.read_engines(), {
            "other/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "other/Model"},
        })
        self.assertEqual(
            sorted(str(path.relative_to(self.model_dir)) for path in self.model_dir.rglob("*")),
            original_files,
        )
        self.assertEqual(
            self.model_dir.joinpath("config.json").read_bytes(), original_config
        )
        self.assertEqual(len(self.backups()), 1)

    def test_remove_refuses_a_hub_folder_made_by_another_tool(self):
        (self.hub_folder / "refs").mkdir(parents=True)
        (self.hub_folder / "refs" / "main").write_text("another revision\n", encoding="utf-8")
        self.engines.write_text(json.dumps({
            MODEL_ID: {"base_url": BASE_URL, "model": MODEL_ID},
        }), encoding="utf-8")
        original = self.engines.read_bytes()

        code, _, errors = self.run_remove()

        self.assertNotEqual(code, 0)
        self.assertIn("not made by this tool", errors)
        self.assertTrue(self.hub_folder.exists())
        self.assertEqual(self.engines.read_bytes(), original)
        self.assertEqual(self.backups(), [])

    def test_remove_reports_missing_folder_and_entry_and_changes_nothing(self):
        self.engines.write_text(json.dumps({
            "other/Model": {"base_url": "http://127.0.0.1:8092/v1", "model": "other/Model"},
        }), encoding="utf-8")
        original = self.engines.read_bytes()

        code, output, errors = self.run_remove()

        self.assertEqual(code, 0, errors)
        self.assertIn("skipped", output)
        self.assertEqual(self.engines.read_bytes(), original)
        self.assertEqual(self.backups(), [])


if __name__ == "__main__":
    unittest.main()
