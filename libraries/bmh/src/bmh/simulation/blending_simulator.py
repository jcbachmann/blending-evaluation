from pandas import DataFrame

from ..benchmark.material_deposition import Material, MaterialDeposition


class BlendingSimulator:
    def __init__(self, bed_size_x: float, bed_size_z: float, **_kwargs):
        """
        Initialize blending simulator interface

        :param bed_size_x: bed size of blending bed in x direction (along the bed, stacker travel direction) in meters
        :param bed_size_z: bed size of blending bed in z direction (across the bed) in meters
        :param kwargs: optional additional parameters which are ignored in this interface implementation
        """
        self.bed_size_x = bed_size_x
        self.bed_size_z = bed_size_z

    def stack(self, timestamp: float, x: float, z: float, volume: float, parameter: list[float]) -> None:
        """
        Stacks specific volume of material with a list of parameters at position (x, z)

        :param timestamp: current timestamp
        :param x: x-position where material is stacked
        :param z: z-position where material is stacked
        :param volume: amount of stacked material
        :param parameter: list of parameters for stacked material
        """
        raise NotImplementedError()

    def reclaim(self) -> list[list[float | list[float]]]:
        """
        Reclaims the complete stockpile

        :return: list of volumes and material parameters after reclaiming the stockpile
        """
        raise NotImplementedError()

    def drop_grid(self) -> tuple[float, float]:
        """
        Cell size in x and z at which this simulator distinguishes drop positions: `stack_reclaim` drops the material continuously on this
        grid (`MaterialDeposition.drops`).
        """
        raise NotImplementedError()

    def stack_reclaim(self, material_deposition: MaterialDeposition) -> Material:
        """
        Stack material according to material deposition and reclaim into new blended material.

        :param material_deposition: material and deposition data, stacked as continuous drops on the simulator's grid
        :return: reclaimed material
        """

        # call self.stack for every drop
        drops = material_deposition.drops(*self.drop_grid())
        param_cols = material_deposition.material.get_parameter_columns()
        material_deposition_data = drops.filter(["timestamp", "x", "z", "volume"]).to_dict(orient="records")
        material_deposition_parameters = drops.filter(param_cols).to_dict(orient="split")["data"]
        for i, p in enumerate(material_deposition_parameters):
            material_deposition_data[i]["parameter"] = p  # WTF? Parameter? Multiple parameters?

        for row in material_deposition_data:
            self.stack(**row)

        # reclaim stacked material
        data_list = self.reclaim()

        # reorganize reclaimed material into pandas DataFrame
        data_dict = (
            DataFrame(
                [row[2] for row in data_list],
                columns=material_deposition.material.get_parameter_columns(),
            )
            .fillna(0)
            .to_dict(orient="list")
        )
        data_dict["x"] = [row[0] for row in data_list]
        data_dict["volume"] = [row[1] for row in data_list]
        data = DataFrame(data_dict)

        # Extract reclaimer speed from deposition meta
        reclaim_x_per_s = material_deposition.deposition.meta.reclaim_x_per_s

        # calculate timestamp column from x positions
        data["timestamp"] = data["x"] / reclaim_x_per_s

        # reorder columns; the reclaimer position x stays, as in BslBlendingSimulator, for the evaluation against the ideal stockpile
        data = data[["timestamp", "x", "volume", *material_deposition.material.get_parameter_columns()]]

        return Material.from_data(data, category="reclaimed")
