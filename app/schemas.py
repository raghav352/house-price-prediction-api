
from pydantic import BaseModel, Field


class HouseFeatures(BaseModel):

    MedInc: float = Field(
        ...,
        description="Median income in tens of thousands of USD"
    )

    HouseAge: float = Field(
        ...,
        description="Median house age in years"
    )

    AveRooms: float = Field(
        ...,
        gt=0,
        description="Average rooms per household"
    )

    AveBedrms: float = Field(
        ...,
        gt=0,
        description="Average bedrooms per household"
    )

    Population: float = Field(
        ...,
        ge=0,
        description="Population"
    )

    AveOccup: float = Field(
        ...,
        gt=0,
        description="Average household occupancy"
    )

    Latitude: float = Field(
        ...,
        ge=-90,
        le=90
    )

    Longitude: float = Field(
        ...,
        ge=-180,
        le=180
    )

    def to_feature_dict(self):
        return self.model_dump()
