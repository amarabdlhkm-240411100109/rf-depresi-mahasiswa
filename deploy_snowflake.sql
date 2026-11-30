-- =====================================================================
-- Deploy website RF Depresi Mahasiswa ke Streamlit in Snowflake
-- Jalankan di Snowsight: Projects > Workspaces/Worksheets > SQL worksheet baru.
-- Jalankan per LANGKAH (blok demi blok), bukan sekaligus.
-- =====================================================================

-- LANGKAH 1. Siapkan database, schema, dan stage untuk file app
USE ROLE ACCOUNTADMIN;
CREATE DATABASE IF NOT EXISTS RF_DEPRESI;
CREATE SCHEMA IF NOT EXISTS RF_DEPRESI.APP;
CREATE STAGE IF NOT EXISTS RF_DEPRESI.APP.KODE_APP DIRECTORY = (ENABLE = TRUE);

-- Cek warehouse dan compute pool yang tersedia di akun trial.
-- Catat nama warehouse (biasanya COMPUTE_WH) dan compute pool (biasanya SYSTEM_COMPUTE_POOL_CPU).
SHOW WAREHOUSES;
SHOW COMPUTE POOLS;

-- LANGKAH 2. Upload file lewat Snowsight (lihat petunjuk), lalu pastikan susunannya benar.
-- Harus ada 15 file, termasuk app/app.py, app/halaman/..., app/Dataset/..., app/.streamlit/config.toml
LIST @RF_DEPRESI.APP.KODE_APP;

-- LANGKAH 2b. Kalau hasil LIST menunjukkan semua file menumpuk di root stage (kode_app/app.py,
-- kode_app/beranda.py, ...), salin ke susunan folder yang benar:
COPY FILES INTO @RF_DEPRESI.APP.KODE_APP/app/
  FROM @RF_DEPRESI.APP.KODE_APP
  FILES = ('app.py', 'rf_depresi.py', 'tampilan.py', 'requirements.txt');
COPY FILES INTO @RF_DEPRESI.APP.KODE_APP/app/halaman/
  FROM @RF_DEPRESI.APP.KODE_APP
  FILES = ('beranda.py', 'data_awal.py', 'preprocessing.py', 'agregasi.py', 'eda.py',
           'modeling.py', 'evaluasi.py', 'leakage.py', 'prediksi.py');
COPY FILES INTO @RF_DEPRESI.APP.KODE_APP/app/Dataset/
  FROM @RF_DEPRESI.APP.KODE_APP
  FILES = ('Student Depression Dataset.csv');
COPY FILES INTO @RF_DEPRESI.APP.KODE_APP/app/.streamlit/
  FROM @RF_DEPRESI.APP.KODE_APP
  FILES = ('config.toml');
LIST @RF_DEPRESI.APP.KODE_APP/app;

-- LANGKAH 3. Izinkan app mengunduh paket dari PyPI (scikit-learn, plotly)
GRANT DATABASE ROLE SNOWFLAKE.PYPI_REPOSITORY_USER TO ROLE ACCOUNTADMIN;

-- LANGKAH 4. Buat app Streamlit (container runtime).
-- Ganti COMPUTE_WH / SYSTEM_COMPUTE_POOL_CPU kalau nama di LANGKAH 1 berbeda.
CREATE OR REPLACE STREAMLIT RF_DEPRESI.APP.RF_DEPRESI_MAHASISWA
  FROM '@RF_DEPRESI.APP.KODE_APP/app'
  MAIN_FILE = 'app.py'
  RUNTIME_NAME = 'SYSTEM$ST_CONTAINER_RUNTIME_PY3_11'
  COMPUTE_POOL = SYSTEM_COMPUTE_POOL_CPU
  QUERY_WAREHOUSE = COMPUTE_WH
  TITLE = 'Deteksi Depresi Mahasiswa - Random Forest';

ALTER STREAMLIT RF_DEPRESI.APP.RF_DEPRESI_MAHASISWA
  SET ARTIFACT_REPOSITORIES = (snowflake.snowpark.pypi_shared_repository);

ALTER STREAMLIT RF_DEPRESI.APP.RF_DEPRESI_MAHASISWA ADD LIVE VERSION FROM LAST;

-- Selesai. Buka: Projects > Streamlit > RF_DEPRESI_MAHASISWA

-- ---------------------------------------------------------------------
-- CADANGAN: kalau LANGKAH 3/ALTER ARTIFACT_REPOSITORIES ditolak di akun trial,
-- pakai external access integration ke PyPI sebagai gantinya:
-- CREATE OR REPLACE EXTERNAL ACCESS INTEGRATION PYPI_ACCESS
--   ALLOWED_NETWORK_RULES = (snowflake.external_access.pypi_rule)
--   ENABLED = TRUE;
-- ALTER STREAMLIT RF_DEPRESI.APP.RF_DEPRESI_MAHASISWA UNSET ARTIFACT_REPOSITORIES;
-- ALTER STREAMLIT RF_DEPRESI.APP.RF_DEPRESI_MAHASISWA
--   SET EXTERNAL_ACCESS_INTEGRATIONS = (PYPI_ACCESS);
--
-- UPDATE KODE nanti: upload ulang file yang berubah ke stage (path yang sama), lalu jalankan
-- lagi LANGKAH 4 (CREATE OR REPLACE ... sampai ADD LIVE VERSION), karena Snowflake hanya
-- menyalin file dari stage saat CREATE.
