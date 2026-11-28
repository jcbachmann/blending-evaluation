import logging
import os
import uuid
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pandas as pd
from pandas import DataFrame


def read_data_file(data_file: str) -> DataFrame:
    """
    Read data file provided in the arguments from tab separated file

    :param data_file: file which is read into pandas DataFrame
    :return: pandas DataFrame containing data contained in data_file
    """
    logger = logging.getLogger(__name__)
    logger.debug(f'Reading data file "{data_file}"')
    if not os.path.isfile(data_file):
        raise OSError(f'Data file "{data_file}" does not exist')

    data = pd.read_csv(data_file, sep="\t")
    logger.debug(f'"{data_file}" data:\n{data.describe()}')

    return data


def write_data_file(data: DataFrame, data_file: str):
    """
    Write data file provided in the arguments to tab separated file

    :param data: pandas DataFrame containing data which is written to data_file
    :param data_file: file which is written from pandas DataFrame
    """
    logger = logging.getLogger(__name__)
    logger.debug(f'Writing data file "{data_file}"')

    data.to_csv(data_file, sep="\t", index=False)


def check_required_columns(data: DataFrame, required_columns: Sequence[str]) -> None:
    """
    Data is check whether all required columns are provided. A ValueError is raised if the data does not contain all
    required columns.

    :param data: data for which the check is performed
    :param required_columns: list of required columns
    """
    required_columns_str = ", ".join(required_columns)
    if not set(required_columns).issubset(data.columns):
        raise ValueError(f"Data does not contain all required columns: {required_columns_str}")


class Material:
    """
    Object managing material data
    """

    REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ("timestamp", "volume")
    OPTIONAL_COLUMNS: ClassVar[tuple[str, ...]] = ("x",)

    def __init__(self, *, meta: "MaterialMeta", data: DataFrame):
        self.meta = meta
        self.data = data
        check_required_columns(self.data, Material.REQUIRED_COLUMNS)

    def get_parameter_columns(self) -> list[str]:
        return list(set(self.data.columns).difference(Material.REQUIRED_COLUMNS + Material.OPTIONAL_COLUMNS))

    def get_volume(self):
        return self.data["volume"].sum()

    @classmethod
    def from_data(cls, data: DataFrame, *, identifier: str | None = None, category: str = "from data"):
        if identifier is None:
            identifier = str(uuid.uuid4())
        meta = MaterialMeta(
            identifier,
            path="",
            meta_dict={
                "label": f"Material {identifier}",
                "description": f"Created from data with length ({data.shape[0]})",
                "category": category,
                "time": data["timestamp"].max(),
                "volume": data["volume"].sum(),
                "data": None,
            },
        )
        material = cls(meta=meta, data=data)
        meta.data = material
        return material

    def copy(self):
        material = Material(
            meta=self.meta.copy(),
            data=self.data.copy(),
        )
        material.meta.data = material
        return material


class MaterialMeta:
    """
    Object managing meta information of one material
    """

    def __init__(self, identifier: str, path: str, meta_dict: dict):
        """
        :param identifier: unique identifier of this material
        :param path: directory where meta.json and data for this material are stored
        :param meta_dict: dict parsed from json file
        """
        self.identifier = identifier
        self.path = path

        # copy data read from json file
        self.label = meta_dict["label"]
        self.description = meta_dict["description"]
        self.category = meta_dict["category"]
        self.time = meta_dict["time"]
        self.volume = meta_dict["volume"]
        self.data_file = meta_dict["data"]
        self.prediction_file = meta_dict.get("prediction")

        # original data read from json file and stored in dict
        self.meta_dict = meta_dict

        # data buffer
        self.data: Material | None = None
        self.prediction: Material | None = None

    def __str__(self) -> str:
        return self.identifier

    def get_material(self) -> Material:
        """
        Load data file on first call and buffer data to avoid unnecessary loading of data files

        :return: Material object containing data for this material
        """
        if self.data is None:
            material_data = read_data_file(os.path.join(self.path, self.data_file))
            self.data = Material(meta=self, data=material_data)

        return self.data

    def get_prediction(self) -> Material | None:
        """
        Load data file on first call and buffer data to avoid unnecessary loading of data files

        :return: Material object containing data for this prediction, None if there is no prediction file
        """
        if self.prediction is None and self.prediction_file is not None:
            prediction_data = read_data_file(os.path.join(self.path, self.prediction_file))
            self.prediction = Material(meta=self, data=prediction_data)

        return self.prediction

    def to_dict(self):
        self.meta_dict.update(
            {
                "label": self.label,
                "description": self.description,
                "category": self.category,
                "time": self.time,
                "volume": self.volume,
                "data": self.data_file,
                "prediction": self.prediction_file,
            }
        )
        return self.meta_dict

    def copy(self, copy_data: bool = False):
        meta = MaterialMeta(
            identifier=self.identifier,
            path=self.path,
            meta_dict=self.to_dict().copy(),
        )
        if copy_data and self.data:
            meta.data = self.data.copy()
        return meta


class Deposition:
    """
    Object managing deposition data
    """

    REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ("timestamp", "x", "z")

    def __init__(self, *, meta: "DepositionMeta", data: DataFrame):
        self.meta = meta
        self.data = data
        check_required_columns(self.data, Deposition.REQUIRED_COLUMNS)

    @classmethod
    def from_data(
        cls,
        data: DataFrame,
        *,
        identifier: str | None = None,
        bed_size_x: float,
        bed_size_z: float,
        reclaim_x_per_s: float,
    ):
        if identifier is None:
            identifier = str(uuid.uuid4())
        meta = DepositionMeta(
            identifier,
            path="",
            meta_dict={
                "label": f"Deposition {identifier}",
                "description": f"Created from data with length ({data.shape[0]})",
                "category": "from_data",
                "time": data["timestamp"].max(),
                "data": None,
                "bed_size_x": bed_size_x,
                "bed_size_z": bed_size_z,
                "reclaim_x_per_s": reclaim_x_per_s,
            },
        )
        return cls(meta=meta, data=data)

    def __str__(self):
        out = f"{self.meta.identifier}\n"
        out += self.data.to_string()
        return out

    def copy(self):
        return Deposition(
            meta=self.meta.copy(),
            data=self.data.copy(),
        )

    @staticmethod
    def create_empty(*, identifier: str | None = None, bed_size_x: float, bed_size_z: float, reclaim_x_per_s: float):
        if identifier is None:
            identifier = str(uuid.uuid4())
        meta = DepositionMeta.create_empty(
            identifier=identifier,
            bed_size_x=bed_size_x,
            bed_size_z=bed_size_z,
            reclaim_x_per_s=reclaim_x_per_s,
        )
        return meta.data

    @staticmethod
    def create_empty_data():
        return DataFrame({c: pd.Series(dtype=np.dtype("float")) for c in Deposition.REQUIRED_COLUMNS})


class DepositionMeta:
    """
    Object managing meta information of one deposition
    """

    def __init__(self, identifier: str, path: str, meta_dict: dict):
        """
        :param identifier: unique identifier of this deposition
        :param path: directory where meta.json and data for this deposition are stored
        :param meta_dict: dict parsed from json file
        """
        self.identifier = identifier
        self.path = path

        # copy data read from json file
        self.label = meta_dict["label"]
        self.description = meta_dict["description"]
        self.category = meta_dict["category"]
        self.time = meta_dict["time"]
        self.data_file = meta_dict["data"]
        self.bed_size_x = meta_dict["bed_size_x"]
        self.bed_size_z = meta_dict["bed_size_z"]
        self.reclaim_x_per_s = meta_dict["reclaim_x_per_s"]

        # original data read from json file and stored in dict
        self.meta_dict = meta_dict

        # data buffer
        self.data: Deposition | None = None

    def __str__(self) -> str:
        return self.identifier

    def get_deposition(self) -> Deposition:
        """
        Load data file on first call and buffer data to avoid unnecessary loading of data files

        :return: Deposition object containing data for this deposition
        """
        if self.data is None:
            deposition_data = read_data_file(os.path.join(self.path, self.data_file))
            self.data = Deposition(meta=self, data=deposition_data)

        return self.data

    def to_dict(self):
        self.meta_dict.update(
            {
                "label": self.label,
                "description": self.description,
                "category": self.category,
                "time": self.time,
                "data": self.data_file,
                "bed_size_x": self.bed_size_x,
                "bed_size_z": self.bed_size_z,
                "reclaim_x_per_s": self.reclaim_x_per_s,
            }
        )
        return self.meta_dict

    def copy(self, copy_data: bool = False):
        meta = DepositionMeta(
            identifier=self.identifier,
            path=self.path,
            meta_dict=self.to_dict().copy(),
        )
        if copy_data and self.data:
            meta.data = self.data.copy()
        return meta

    @classmethod
    def create_empty(
        cls,
        *,
        identifier: str | None = None,
        bed_size_x: float,
        bed_size_z: float,
        reclaim_x_per_s: float,
    ):
        if identifier is None:
            identifier = str(uuid.uuid4())
        meta = cls(
            identifier=identifier,
            path="",
            meta_dict={
                "label": f"Deposition {identifier}",
                "description": "Created empty",
                "category": "empty",
                "time": 0.0,
                "data": None,
                "bed_size_x": bed_size_x,
                "bed_size_z": bed_size_z,
                "reclaim_x_per_s": reclaim_x_per_s,
            },
        )
        meta.data = Deposition(
            meta=meta,
            data=Deposition.create_empty_data(),
        )
        return meta


class MaterialDeposition:
    """
    The combination of a material and a deposition: the material flows evenly over its portions' times (`portion_bounds`) while the
    stacker follows the deposition, linear between its positions. Simulators stack it as continuous drops on their own grid (`drops`).
    """

    def __init__(self, material: Material, deposition: Deposition):
        """
        :param material: material data which is combined with deposition data
        :param deposition: deposition data which is combined with material data
        """
        self.material = material
        self.deposition = deposition

    def drops(self, cell_x: float, cell_z: float) -> DataFrame:
        """
        The material as continuous drops on a grid of cell_x by cell_z (the simulator's resolution, `bmh.helpers.continuous_drops.drop_grid`):
        every cell the stacker crosses gets the volume flowing while the stacker is over it. Columns timestamp (the mean time of the drop's
        material), x, z, volume and the material's parameter columns.
        """
        from ..helpers.continuous_drops import material_deposition_drops

        parameter_columns = self.material.get_parameter_columns()
        material, deposition = self.material.data, self.deposition.data
        rows = material_deposition_drops(
            material["timestamp"].to_numpy(dtype=float),
            material["volume"].to_numpy(dtype=float),
            material[parameter_columns].to_numpy(dtype=float).reshape(len(material), len(parameter_columns)),
            deposition["timestamp"].to_numpy(dtype=float),
            deposition["x"].to_numpy(dtype=float),
            deposition["z"].to_numpy(dtype=float),
            cell_x,
            cell_z,
            with_times=True,
        )
        return DataFrame(rows, columns=["timestamp", "x", "z", "volume", *parameter_columns])

    def point_drops(self) -> DataFrame:
        """
        Every material portion stacked at the one stacker position of its timestamp, as all simulations did before simulator release
        2026.3. Only for reproducing those results: it turns a moving stacker into separate piles whenever the portions are large compared
        to the distance the stacker travels meanwhile (F1 off by 40 to 136 % for 50 portions on a 60 m bed).
        """
        data = self.material.data.copy()
        data["x"] = np.interp(data["timestamp"], self.deposition.data["timestamp"], self.deposition.data["x"])
        data["z"] = np.interp(data["timestamp"], self.deposition.data["timestamp"], self.deposition.data["z"])
        return data
