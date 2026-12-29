import hashlib
import threading
from dataclasses import dataclass
from typing import Annotated, Any, Union
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_serializer

from prefect.exceptions import HashError
from prefect.serializers import JSONSerializer
from prefect.utilities.hashing import file_hash, hash_objects, stable_hash


@pytest.mark.parametrize(
    "inputs,hash_algo,expected",
    [
        (("hello",), None, "5d41402abc4b2a76b9719d911017c592"),
        (("goodbye",), None, "69faab6268350295550de7d587bc323d"),
        ((b"goodbye",), None, "69faab6268350295550de7d587bc323d"),
        (("hello", "goodbye"), None, "441add4718519b71e42d329a834d6d5e"),
        (("hello", b"goodbye"), None, "441add4718519b71e42d329a834d6d5e"),
        (("goodbye", "hello"), None, "c04d8ccb6b9368703e62be93358094f9"),
        (
            ("goodbye", "hello"),
            hashlib.sha256,
            "b0ea3cd336c7962e2be976c5ee262bb986df79ea32d1fda1872cf146d982a641",
        ),
        (
            ("hello", b"goodbye"),
            hashlib.sha256,
            "3e4dc8cb9fce3f3e0aea6905faf58fd5baba4981c4f043ae03f58ef6a331de2f",
        ),
    ],
)
def test_stable_hash(inputs, hash_algo, expected):
    if hash_algo is None:
        assert stable_hash(*inputs) == expected
    else:
        assert stable_hash(*inputs, hash_algo=hash_algo) == expected


class TestFileHash:
    def test_file_hash_returns_string(self):
        assert isinstance(file_hash(__file__), str)

    def test_file_hash_requires_path(self):
        with pytest.raises(TypeError, match="path"):
            file_hash()

    def test_file_hash_raises_if_path_doesnt_exist(self, tmp_path):
        fake_path = tmp_path.joinpath("foobar.txt")

        with pytest.raises(FileNotFoundError):
            file_hash(path=fake_path)

    def test_file_hash_hashes(self, tmp_path):
        with open(tmp_path.joinpath("test.py"), "w") as f:
            f.write("0")

        val = file_hash(tmp_path.joinpath("test.py"))
        assert val == hashlib.md5(b"0").hexdigest()
        # Check if the hash is stable
        assert val == "cfcd208495d565ef66e7dff9f98764da"


class TestHashObjects:
    def test_hash_objects_handles_unhashable_objects_gracefully(self):
        """Test that unhashable objects return None by default"""
        lock = threading.Lock()
        result = hash_objects({"data": "hello", "lock": lock})
        assert result is None

    def test_hash_objects_raises_with_helpful_message(self):
        """Test that unhashable objects raise HashError when raise_on_failure=True"""
        lock = threading.Lock()
        mock_file = MagicMock()
        mock_file.__str__ = lambda _: "<file object>"

        with pytest.raises(HashError) as exc:
            hash_objects(
                {"data": "hello", "lock": lock, "file": mock_file},
                raise_on_failure=True,
            )

        error_msg = str(exc.value)
        assert "Unable to create hash" in error_msg
        assert "JSON error" in error_msg
        assert "Pickle error" in error_msg

    @pytest.mark.parametrize(
        "a,b",
        [
            ((1, 2, 3), [1, 2, 3]),
            ({"x": (1, 2, 3)}, {"x": [1, 2, 3]}),
            ({"x": [(1, 2)]}, {"x": [[1, 2]]}),
            ({1: "a", 2: "b"}, {"1": "a", "2": "b"}),
            ({True: "a"}, {"true": "a"}),
            ({None: "a"}, {"null": "a"}),
            ({1: "a"}, {True: "a"}),
            ({"x": {1: "a"}}, {"x": {"1": "a"}}),
            ((1, 2), {"__tuple__": [1, 2]}),
            ({1: "a"}, {"__dict__": [[1, "a"]]}),
            (((1, 2),), ({"__tuple__": [1, 2]},)),
            ({1: {"__dict__": [[1, "a"]]}}, {1: {1: "a"}}),
        ],
    )
    def test_hash_objects_distinguishes_types_json_conflates(self, a, b):
        assert hash_objects(a) != hash_objects(b)
        assert hash_objects(x=a) != hash_objects(x=b)

    def test_hash_objects_non_string_key_dicts_ignore_insertion_order(self):
        assert hash_objects({1: "a", "b": 2, None: 3}) == hash_objects(
            {None: 3, "b": 2, 1: "a"}
        )

    @pytest.mark.parametrize(
        "value,expected",
        [
            ({"__tuple__": [1, 2]}, "0ec37ee9aedc75d89ae93290c56c0bfa"),
            ({"a": {"__dict__": [[1, "a"]]}}, "27b3f9b96b0f98ea554f86eb4f8555ca"),
        ],
    )
    def test_hash_objects_is_unchanged_for_json_native_inputs_using_tag_keys(
        self, value, expected
    ):
        assert hash_objects(value) == expected

    def test_hash_objects_is_unchanged_for_json_native_inputs(self):
        assert (
            hash_objects({"x": [1, 2, 3], "y": {"z": None}}, k={"q": [1]})
            == "545bbf5dffb19812091387db64bb8755"
        )

    def test_hash_objects_falls_back_to_pickle_for_unsupported_keys(self):
        assert hash_objects({(1, 2): "a"}) == hash_objects({(1, 2): "a"})
        assert hash_objects({(1, 2): "a"}) != hash_objects({(1, 3): "a"})

    def test_hash_objects_handles_self_referential_containers(self):
        data: list[object] = [1]
        data.append(data)
        assert hash_objects(data) is not None


class Optimizer(BaseModel):
    lr: float = 0.1


class Adam(Optimizer):
    beta: float = 0.9


class SGD(Optimizer):
    beta: float = 0.9


@dataclass
class Run:
    optimizer: Optimizer


@dataclass
class StringAnnotatedRun:
    optimizer: "Optimizer"


class Stages(BaseModel):
    model_config = ConfigDict(extra="allow")

    optimizers: dict[str, Optimizer] = {}


class Job(BaseModel):
    optimizer: Optimizer = Optimizer()
    fallback: Optimizer = Optimizer()
    schedule: list[Optimizer] = []


class TestHashObjectsNestedModels:
    @pytest.mark.parametrize(
        "left,right",
        [
            pytest.param(
                Job(optimizer=Adam(beta=0.1)),
                Job(optimizer=Adam(beta=0.2)),
                id="subclass-field",
            ),
            pytest.param(
                Job(optimizer=Adam()), Job(optimizer=SGD()), id="subclass-type"
            ),
            pytest.param(
                Job(optimizer=Adam()), Job(fallback=Adam()), id="field-position"
            ),
            pytest.param(
                Job(schedule=[Adam(beta=0.1)]),
                Job(schedule=[Adam(beta=0.2)]),
                id="container",
            ),
            pytest.param(
                Stages(optimizers={"train": Adam(beta=0.1), "eval": Adam(beta=0.2)}),
                Stages(optimizers={"eval": Adam(beta=0.1), "train": Adam(beta=0.2)}),
                id="dict-keys",
            ),
            pytest.param(
                Stages(train=Adam(), eval=SGD()),
                Stages(eval=Adam(), train=SGD()),
                id="extra-fields",
            ),
            pytest.param(Run(Adam()), Run(SGD()), id="dataclass"),
            pytest.param([Job(optimizer=Adam())], [Job(optimizer=SGD())], id="in-list"),
        ],
    )
    def test_distinguishes_nested_models(self, left: Any, right: Any):
        assert hash_objects(left) != hash_objects(right)
        assert hash_objects(left) == hash_objects(left)

    def test_distinguishes_union_members_with_equal_fields(self):
        class Left(BaseModel):
            value: int = 1

        class Right(BaseModel):
            value: int = 1

        class Config(BaseModel):
            side: Union[Left, Right]

        assert hash_objects(Config(side=Left())) != hash_objects(Config(side=Right()))

    def test_distinguishes_deeply_nested_models(self):
        class Pipeline(BaseModel):
            job: Job

        assert hash_objects(
            Pipeline(job=Job(optimizer=Adam(beta=0.1)))
        ) != hash_objects(Pipeline(job=Job(optimizer=Adam(beta=0.2))))

    def test_ignores_dict_insertion_order(self):
        train, evaluate = Adam(beta=0.1), Adam(beta=0.2)

        assert hash_objects(
            Stages(optimizers={"train": train, "eval": evaluate})
        ) == hash_objects(Stages(optimizers={"eval": evaluate, "train": train}))

    @pytest.mark.parametrize(
        "obj",
        [
            Job(schedule=[Optimizer(lr=0.5)]),
            Run(Optimizer()),
            StringAnnotatedRun(Optimizer()),
        ],
        ids=["model", "dataclass", "string-annotations"],
    )
    def test_hash_is_unchanged_when_nested_types_match_the_declared_types(
        self, obj: Any
    ):
        assert hash_objects(obj) == stable_hash(
            JSONSerializer(dumps_kwargs={"sort_keys": True}).dumps(((obj,), {}))
        )

    def test_ignores_nested_models_that_are_left_out_of_the_dump(self):
        class Config(BaseModel):
            excluded: Optimizer = Field(default=Adam(), exclude=True)
            annotated: Annotated[Optimizer, PlainSerializer(lambda _: None)] = Adam()
            decorated: Optimizer = Adam()

            @field_serializer("decorated")
            def serialize_decorated(self, value: Optimizer) -> None:
                return None

        other = SGD(beta=0.5)
        assert hash_objects(Config()) == hash_objects(
            Config(excluded=other, annotated=other, decorated=other)
        )
