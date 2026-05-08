import numpy as np

def find_closest_match(target_features, db_records):
    """
    Finds the closest match for the target_features from db_records.
    
    target_features: list of floats (normalized landmarks)
    db_records: list of dictionaries from database.get_project_features()
        each dict has 'file_path', 'frame_index', 'feature_vector'
        
    Returns: The dictionary of the closest record, or None if no records.
    """
    if not db_records or not target_features:
        return None
        
    target_arr = np.array(target_features)
    
    min_dist = float('inf')
    best_match = None
    
    for record in db_records:
        record_arr = np.array(record['feature_vector'])
        
        # Ensure dimensions match (they should if they are the same feature type)
        if target_arr.shape == record_arr.shape:
            # Calculate Euclidean distance
            dist = np.linalg.norm(target_arr - record_arr)
            
            if dist < min_dist:
                min_dist = dist
                best_match = record
                
    return best_match
