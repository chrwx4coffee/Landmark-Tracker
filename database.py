import sqlite3
import json
import os

DB_PATH = 'eltakip.db'

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            type TEXT NOT NULL,
            target_feature TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER,
            file_path TEXT NOT NULL,
            frame_index INTEGER,
            FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS features (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_id INTEGER,
            feature_vector TEXT NOT NULL,
            FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE
        )
    ''')
    
    conn.commit()
    conn.close()

def create_project(name, type_, target_feature):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO projects (name, type, target_feature) VALUES (?, ?, ?)',
        (name, type_, target_feature)
    )
    project_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return project_id

def get_projects():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM projects ORDER BY created_at DESC')
    projects = cursor.fetchall()
    conn.close()
    return projects

def add_frame_and_feature(project_id, file_path, frame_index, feature_vector):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO frames (project_id, file_path, frame_index) VALUES (?, ?, ?)',
        (project_id, file_path, frame_index)
    )
    frame_id = cursor.lastrowid
    
    cursor.execute(
        'INSERT INTO features (frame_id, feature_vector) VALUES (?, ?)',
        (frame_id, json.dumps(feature_vector))
    )
    
    conn.commit()
    conn.close()

def get_project_features(project_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT frames.file_path, frames.frame_index, features.feature_vector 
        FROM frames 
        JOIN features ON frames.id = features.frame_id 
        WHERE frames.project_id = ?
    ''', (project_id,))
    
    results = []
    for row in cursor.fetchall():
        results.append({
            'file_path': row[0],
            'frame_index': row[1],
            'feature_vector': json.loads(row[2])
        })
    conn.close()
    return results

def delete_project(project_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM projects WHERE id = ?', (project_id,))
    conn.commit()
    conn.close()

if __name__ == '__main__':
    init_db()
