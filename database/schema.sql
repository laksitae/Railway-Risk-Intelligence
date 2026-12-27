
CREATE TABLE IF NOT EXISTS railway_tracks (
    track_id TEXT PRIMARY KEY,
    track_age REAL,
    traffic_density REAL,
    axle_load REAL,
    temperature REAL,
    rainfall REAL,
    vibration_level REAL,
    track_deformation REAL,
    corrosion_level REAL,
    maintenance_frequency REAL,
    inspection_interval REAL,
    deterioration_score REAL,
    predicted_risk_category TEXT,
    final_risk_score REAL
);

CREATE TABLE IF NOT EXISTS maintenance_records (
    track_id TEXT PRIMARY KEY,
    anomaly_label TEXT,
    anomaly_score REAL,
    maintenance_priority_score REAL,
    maintenance_priority TEXT,
    estimated_maintenance_cost REAL,
    FOREIGN KEY (track_id)
        REFERENCES railway_tracks(track_id)
);

CREATE TABLE IF NOT EXISTS optimization_records (
    track_id TEXT PRIMARY KEY,
    maintenance_priority_score REAL,
    maintenance_priority TEXT,
    estimated_maintenance_cost REAL,
    FOREIGN KEY (track_id)
        REFERENCES railway_tracks(track_id)
);
