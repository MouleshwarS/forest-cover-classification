import numpy as np
import pandas as pd
import torch
import torch.nn as nn

COVER_TYPE_NAMES = {
    0: "1 — Spruce / Fir",
    1: "2 — Lodgepole Pine",
    2: "3 — Ponderosa Pine",
    3: "4 — Cottonwood / Willow",
    4: "5 — Aspen",
    5: "6 — Douglas-fir",
    6: "7 — Krummholz",
}

WILDERNESS_AREAS = {
    "1 — Rawah Wilderness Area": "Wilderness_Area1",
    "2 — Neota Wilderness Area": "Wilderness_Area2",
    "3 — Comanche Peak Wilderness Area": "Wilderness_Area3",
    "4 — Cache la Poudre Wilderness Area": "Wilderness_Area4",
}

SOIL_DESCRIPTIONS = {
    1: "Soil 1 — Cathedral family - Rock outcrop complex, extremely stony",
    2: "Soil 2 — Vanet - Ratake families complex, very stony",
    3: "Soil 3 — Haploborolis - Rock outcrop complex, rubbly",
    4: "Soil 4 — Ratake family - Rock outcrop complex, rubbly",
    5: "Soil 5 — Vanet family - Rock outcrop complex, rubbly",
    6: "Soil 6 — Vanet - Wetmore families - Rock outcrop complex, stony",
    7: "Soil 7 — Gothic family",
    8: "Soil 8 — Supervisor - Limber families complex",
    9: "Soil 9 — Troutville family, very stony",
    10: "Soil 10 — Bullwark - Catamount families - Rock outcrop complex, rubbly",
    11: "Soil 11 — Bullwark - Catamount families - Rock land complex, rubbly",
    12: "Soil 12 — Legault family - Rock land complex, stony",
    13: "Soil 13 — Catamount family - Rock land - Bullwark family complex, rubbly",
    14: "Soil 14 — Pachic Argiborolis - Aquolis complex",
    15: "Soil 15 — Unspecified in the USFS Soil and ELU Survey",
    16: "Soil 16 — Cryaquolis - Cryoborolis complex",
    17: "Soil 17 — Gateview family - Cryaquolis complex",
    18: "Soil 18 — Rogert family, very stony",
    19: "Soil 19 — Typic Cryaquolis - Borohemists complex",
    20: "Soil 20 — Typic Cryaquepts - Typic Cryaquolls complex",
    21: "Soil 21 — Typic Cryaquolls - Leighcan family, till substratum complex",
    22: "Soil 22 — Leighcan family, till substratum, extremely bouldery",
    23: "Soil 23 — Leighcan family, till substratum - Typic Cryaquolls complex",
    24: "Soil 24 — Leighcan family, extremely stony",
    25: "Soil 25 — Leighcan family, warm, extremely stony",
    26: "Soil 26 — Granile - Catamount families complex, very stony",
    27: "Soil 27 — Leighcan family, warm - Rock outcrop complex, extremely stony",
    28: "Soil 28 — Leighcan family - Rock outcrop complex, extremely stony",
    29: "Soil 29 — Como - Legault families complex, extremely stony",
    30: "Soil 30 — Como family - Rock land - Legault family complex, extremely stony",
    31: "Soil 31 — Leighcan - Catamount families complex, extremely stony",
    32: "Soil 32 — Catamount family - Rock outcrop - Leighcan family complex, extremely stony",
    33: "Soil 33 — Leighcan - Catamount families - Rock outcrop complex, extremely stony",
    34: "Soil 34 — Cryorthents - Rock land complex, extremely stony",
    35: "Soil 35 — Cryumbrepts - Rock outcrop - Cryaquepts complex",
    36: "Soil 36 — Bross family - Rock land - Cryumbrepts complex, extremely stony",
    37: "Soil 37 — Rock outcrop - Cryumbrepts - Cryorthents complex, extremely stony",
    38: "Soil 38 — Leighcan - Moran families - Cryaquolls complex, extremely stony",
    39: "Soil 39 — Moran family - Cryorthents - Leighcan family complex, extremely stony",
    40: "Soil 40 — Moran family - Cryorthents - Rock land complex, extremely stony",
}

RAW_COLUMNS = (
    [
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
    ]
    + [f"Wilderness_Area{i}" for i in range(1, 5)]
    + [f"Soil_Type{i}" for i in range(1, 41)]
)


def add_domain_features(df_in: pd.DataFrame) -> pd.DataFrame:
    X_new = df_in.copy()

    # 1. Hydrology interactions
    X_new["Euclidean_Dist_To_Hydrology"] = np.hypot(
        X_new["Horizontal_Distance_To_Hydrology"],
        X_new["Vertical_Distance_To_Hydrology"],
    )
    X_new["Elevation_Hydrology_Diff"] = (
        X_new["Elevation"] - X_new["Vertical_Distance_To_Hydrology"]
    )

    # 2. Hillshade summary & east-west sun exposure
    X_new["Hillshade_Mean"] = (
        X_new["Hillshade_9am"] + X_new["Hillshade_Noon"] + X_new["Hillshade_3pm"]
    ) / 3.0
    X_new["Hillshade_Range"] = X_new["Hillshade_9am"] - X_new["Hillshade_3pm"]

    # 3. Cyclical encoding for Aspect
    aspect_rad = np.deg2rad(X_new["Aspect"])
    X_new["Aspect_Sin"] = np.sin(aspect_rad)
    X_new["Aspect_Cos"] = np.cos(aspect_rad)

    # 4. Landmark distance aggregations
    X_new["Mean_Landmark_Dist"] = (
        X_new["Horizontal_Distance_To_Hydrology"]
        + X_new["Horizontal_Distance_To_Roadways"]
        + X_new["Horizontal_Distance_To_Fire_Points"]
    ) / 3.0
    X_new["Hydro_Road_Sum"] = (
        X_new["Horizontal_Distance_To_Hydrology"]
        + X_new["Horizontal_Distance_To_Roadways"]
    )
    X_new["Hydro_Fire_Sum"] = (
        X_new["Horizontal_Distance_To_Hydrology"]
        + X_new["Horizontal_Distance_To_Fire_Points"]
    )
    return X_new


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TabularResidualMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 63,
        num_classes: int = 7,
        hidden_dim: int = 512,
        num_blocks: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *[ResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        x = self.blocks(x)
        return self.head(x)