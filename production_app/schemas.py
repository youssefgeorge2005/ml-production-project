from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_radius: float = Field(alias="mean radius", ge=0, allow_inf_nan=False)
    mean_perimeter: float = Field(alias="mean perimeter", ge=0, allow_inf_nan=False)
    mean_area: float = Field(alias="mean area", ge=0, allow_inf_nan=False)
    mean_concavity: float = Field(alias="mean concavity", ge=0, allow_inf_nan=False)
    mean_concave_points: float = Field(
        alias="mean concave points", ge=0, allow_inf_nan=False
    )
    worst_radius: float = Field(alias="worst radius", ge=0, allow_inf_nan=False)
    worst_perimeter: float = Field(alias="worst perimeter", ge=0, allow_inf_nan=False)
    worst_area: float = Field(alias="worst area", ge=0, allow_inf_nan=False)
    worst_concavity: float = Field(alias="worst concavity", ge=0, allow_inf_nan=False)
    worst_concave_points: float = Field(
        alias="worst concave points", ge=0, allow_inf_nan=False
    )


FEATURE_NAMES = tuple(field.alias for field in PredictionRequest.model_fields.values())


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
