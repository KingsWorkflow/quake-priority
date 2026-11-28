from pydantic import BaseModel


class BuildingInput(BaseModel):
    district_id: int
    count_floors_pre_eq: int
    age_building: int
    plinth_area_sq_ft: int
    height_ft_pre_eq: int
    land_surface_condition: str
    foundation_type: str
    roof_type: str
    ground_floor_type: str
    other_floor_type: str
    position: str
    plan_configuration: str


class PredictionOut(BaseModel):
    severe_probability: float
    prediction: int
    priority: str
    model_version: str
