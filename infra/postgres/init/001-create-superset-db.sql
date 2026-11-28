-- Вторая база хранит пользователей, графики и настройки Superset.
SELECT 'CREATE DATABASE superset OWNER cashback'    
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'superset')\gexec
