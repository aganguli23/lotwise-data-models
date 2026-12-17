-- Lotwise Postgres schema (shared by the skeleton and the first full draft).
-- Apply with: psql "$DATABASE_URL" -f db/schema.sql   (idempotent: CREATE ... IF NOT EXISTS)

-- ---------- users & sessions ----------
CREATE TABLE IF NOT EXISTS users (
  id            serial PRIMARY KEY,
  username      text UNIQUE,                 -- admins log in with a username
  email         text UNIQUE,                 -- sellers log in with email
  full_name     text,
  phone         text,
  role          text NOT NULL CHECK (role IN ('seller', 'admin')),
  password_hash text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS sessions (
  token      text PRIMARY KEY,
  user_id    int NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS tc_acceptances (
  id                serial PRIMARY KEY,
  user_id           int NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  intake_session_id int,
  tc_version        text NOT NULL,
  accepted_at       timestamptz NOT NULL DEFAULT now()
);

-- ---------- AI intake ----------
CREATE TABLE IF NOT EXISTS intake_sessions (
  id          serial PRIMARY KEY,
  user_id     int NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  mode        text NOT NULL DEFAULT 'chat' CHECK (mode IN ('chat', 'voice', 'form')),
  status      text NOT NULL DEFAULT 'in_progress' CHECK (status IN ('in_progress', 'review', 'submitted')),
  transcript  jsonb NOT NULL DEFAULT '[]',   -- [{role, text, at}]
  messages    jsonb NOT NULL DEFAULT '[]',   -- raw model conversation (for the agent loop)
  fields      jsonb NOT NULL DEFAULT '{}',   -- field_key -> value
  field_meta  jsonb NOT NULL DEFAULT '{}',   -- field_key -> {filled_by: ai|seller, at}
  subject     jsonb,                         -- resolved lot (bbl, lot area, zoning, FAR, BSF, NTA)
  created_at  timestamptz NOT NULL DEFAULT now(),
  updated_at  timestamptz NOT NULL DEFAULT now()
);

-- ---------- reference data ----------
CREATE TABLE IF NOT EXISTS far_lookup (
  zoning_code            text PRIMARY KEY,
  table_kind             text,
  residential_equivalent text,
  resid_far_narrow       numeric,
  resid_far_wide         numeric,
  wide_narrow_differs    text,
  qah_far_narrow         numeric,
  qah_far_wide           numeric,
  commercial_far         numeric,
  manufacturing_far      numeric,
  max_far_narrow         numeric,
  max_far_use            text,
  max_far_qah_narrow     numeric
);
CREATE TABLE IF NOT EXISTS nta_2020 (
  nta_code text PRIMARY KEY,
  nta_name text NOT NULL,
  borough  text
);
CREATE TABLE IF NOT EXISTS lots_cache (
  bbl        text PRIMARY KEY,
  data       jsonb NOT NULL,
  fetched_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS subway_stations (
  id     text PRIMARY KEY,
  name   text,
  routes text,
  lat    double precision,
  lon    double precision
);
CREATE TABLE IF NOT EXISTS ped_counts (
  loc_id         text PRIMARY KEY,
  street         text,
  borough        text,
  lat            double precision,
  lon            double precision,
  latest_count   numeric,
  latest_period  text
);

-- ---------- comps ----------
CREATE TABLE IF NOT EXISTS dev_site_sales (
  sale_id            text PRIMARY KEY,
  sale_date          date NOT NULL,
  sale_year          int,
  borough_name       text,
  nta_code           text,
  primary_bbl        text,
  lots_in_sale       int,
  zonedist1          text,
  zoning_family      text,
  sale_price         numeric,
  land_sf            numeric,
  bsf                numeric,
  max_far            numeric,
  price_per_bsf      numeric,
  price_per_land_sf  numeric,
  bsf_qah            numeric,
  price_per_bsf_qah  numeric,
  mih                text,
  usable_for_model   boolean,
  ppbsf_outlier      boolean,
  subway_dist_m      numeric,
  dob_nb_filings     int,
  lat                double precision,
  lon                double precision
);
CREATE INDEX IF NOT EXISTS dev_site_sales_latlon ON dev_site_sales (lat, lon);
CREATE INDEX IF NOT EXISTS dev_site_sales_date ON dev_site_sales (sale_date);
CREATE TABLE IF NOT EXISTS comp_features (
  sale_id          text PRIMARY KEY REFERENCES dev_site_sales(sale_id) ON DELETE CASCADE,
  ped_count        numeric,     -- nearest pedestrian count location (latest period)
  ped_dist_m       numeric,
  extra            jsonb NOT NULL DEFAULT '{}'
);

-- ---------- pricing parameters (set by the team) ----------
CREATE TABLE IF NOT EXISTS nta_multiples (
  nta_code    text PRIMARY KEY,
  multiple    numeric NOT NULL DEFAULT 1.0,
  comp_count  int,
  spread      numeric,
  approved_by text,
  updated_at  timestamptz NOT NULL DEFAULT now(),
  notes       text,
  is_placeholder boolean NOT NULL DEFAULT true
);
CREATE TABLE IF NOT EXISTS nta_multiple_history (
  id         serial PRIMARY KEY,
  nta_code   text NOT NULL,
  multiple   numeric NOT NULL,
  changed_by text,
  changed_at timestamptz NOT NULL DEFAULT now(),
  notes      text
);
CREATE TABLE IF NOT EXISTS structure_factors (
  structure  text PRIMARY KEY CHECK (structure IN ('fee', 'ground_lease', 'air_rights')),
  factor     numeric NOT NULL DEFAULT 1.0,
  updated_by text,
  updated_at timestamptz NOT NULL DEFAULT now(),
  notes      text,
  is_placeholder boolean NOT NULL DEFAULT true
);
CREATE TABLE IF NOT EXISTS settings (
  key   text PRIMARY KEY,
  value jsonb NOT NULL
);

-- ---------- ground lease / air rights (manual review, never OCR) ----------
CREATE TABLE IF NOT EXISTS acris_review (
  document_id      text PRIMARY KEY,
  queue            text NOT NULL CHECK (queue IN ('ground_lease', 'air_rights')),
  doc_type         text,
  document_date    date,
  recorded_date    date,
  amount           numeric,
  bbls             text[],
  addresses        text[],
  air_rights_flag  boolean,
  parties          jsonb NOT NULL DEFAULT '[]',
  remarks          text,
  detail_url       text,
  image_url        text,
  status           text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'yes', 'no', 'unsure')),
  reviewer         text,
  reviewed_at      timestamptz,
  review           jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS acris_review_queue ON acris_review (queue, status, document_date DESC);
CREATE TABLE IF NOT EXISTS press_deals (
  id         serial PRIMARY KEY,
  source     text NOT NULL,            -- traded.co / therealdeal / other
  url        text,
  deal_date  date,
  address    text,
  bbl        text,
  structure  text CHECK (structure IN ('fee', 'ground_lease', 'air_rights')),
  price      numeric,
  sf         numeric,
  notes      text,
  entered_by text,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS structure_comps (
  id               serial PRIMARY KEY,
  structure        text NOT NULL CHECK (structure IN ('ground_lease', 'air_rights')),
  source           text NOT NULL,     -- acris_review / press_deal / manual
  source_ref       text,
  bbl              text,
  address          text,
  nta_code         text,
  deal_date        date,
  price            numeric,
  sf               numeric,
  price_per_sf     numeric,
  implied_multiple numeric,           -- from the calibration workbench
  verified         boolean NOT NULL DEFAULT false,
  verified_by      text,
  lat              double precision,
  lon              double precision,
  notes            text,
  created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS calibration_runs (
  id            serial PRIMARY KEY,
  created_by    text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  subject       jsonb NOT NULL,
  sale_price    numeric NOT NULL,
  sale_date     date,
  sf_override   numeric,
  base_ppbsf    numeric,
  comps         jsonb NOT NULL DEFAULT '[]',
  implied       jsonb NOT NULL DEFAULT '{}',   -- {fee, ground_lease, air_rights}
  structure_comp_id int,
  notes         text
);

-- ---------- valuations ----------
CREATE TABLE IF NOT EXISTS valuations (
  id                serial PRIMARY KEY,
  user_id           int REFERENCES users(id) ON DELETE SET NULL,
  intake_session_id int,
  engine            text NOT NULL CHECK (engine IN ('devsite', 'fundamental')),
  structure         text,
  inputs            jsonb NOT NULL DEFAULT '{}',
  subject           jsonb NOT NULL DEFAULT '{}',
  base_ppbsf        numeric,
  nta_multiple      numeric,
  structure_factor  numeric,
  sway              numeric,
  value             numeric,
  value_low         numeric,
  value_high        numeric,
  versions          jsonb NOT NULL DEFAULT '{}',
  explanation       jsonb NOT NULL DEFAULT '{}',
  created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS valuation_comps (
  valuation_id     int NOT NULL REFERENCES valuations(id) ON DELETE CASCADE,
  sale_id          text NOT NULL,
  rank             int,
  score            numeric,
  distance_km      numeric,
  comp_ppbsf       numeric,
  normalized_ppbsf numeric,
  weight           numeric,
  reason           text,
  included         boolean NOT NULL DEFAULT true,
  PRIMARY KEY (valuation_id, sale_id)
);
ALTER TABLE valuation_comps ADD COLUMN IF NOT EXISTS evidence int;       -- 0 to 100, the validation model's score for this sale
CREATE TABLE IF NOT EXISTS comp_overrides (
  id           serial PRIMARY KEY,
  valuation_id int NOT NULL REFERENCES valuations(id) ON DELETE CASCADE,
  sale_id      text NOT NULL,
  action       text NOT NULL CHECK (action IN ('remove', 'add')),
  reason       text,
  user_id      int,
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS reports (
  id           serial PRIMARY KEY,
  valuation_id int NOT NULL REFERENCES valuations(id) ON DELETE CASCADE,
  sha256       text NOT NULL,
  pdf          bytea NOT NULL,
  created_at   timestamptz NOT NULL DEFAULT now()
);

-- ---------- referrals ----------
CREATE TABLE IF NOT EXISTS partners (
  id             serial PRIMARY KEY,
  partner_type   text NOT NULL,   -- listing_broker, appraiser, valuation_firm, attorney, surveyor, photographer, expediter, zoning_consultant
  name           text,
  firm           text,
  license_type   text,
  license_number text,
  license_active boolean,
  county         text,
  boroughs       text[],
  specialties    text,
  website        text,
  phone          text,
  email          text,
  source         text,            -- nys_dos / desk_research / manual
  source_url     text,
  notes          text,
  created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS partner_deals (
  id         serial PRIMARY KEY,
  partner_id int NOT NULL REFERENCES partners(id) ON DELETE CASCADE,
  sale_ref   text,
  role       text,               -- seller-side broker, appraiser, counsel ...
  notes      text
);
CREATE TABLE IF NOT EXISTS referral_optins (
  id            serial PRIMARY KEY,
  user_id       int REFERENCES users(id) ON DELETE SET NULL,
  valuation_id  int REFERENCES valuations(id) ON DELETE SET NULL,
  partner_types text[] NOT NULL,
  consented_at  timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS referral_handoffs (
  id         serial PRIMARY KEY,
  optin_id   int NOT NULL REFERENCES referral_optins(id) ON DELETE CASCADE,
  partner_id int NOT NULL REFERENCES partners(id) ON DELETE CASCADE,
  score      numeric,
  reasons    text,
  status     text NOT NULL DEFAULT 'logged',
  created_at timestamptz NOT NULL DEFAULT now()
);

-- ---------- models & time series (filled after training) ----------
CREATE TABLE IF NOT EXISTS model_registry (
  name       text PRIMARY KEY,     -- comp_ranker, referral_matcher, price_forecast
  version    text,
  kind       text,                 -- baseline / trained
  metrics    jsonb NOT NULL DEFAULT '{}',
  active     boolean NOT NULL DEFAULT true,
  updated_at timestamptz NOT NULL DEFAULT now(),
  notes      text
);
CREATE TABLE IF NOT EXISTS market_index (
  area       text NOT NULL,        -- borough or NTA code
  period     text NOT NULL,        -- e.g. 2025 or 2025Q3
  median_ppbsf numeric,
  n_sales    int,
  PRIMARY KEY (area, period)
);
CREATE TABLE IF NOT EXISTS valuation_snapshots (
  bbl          text NOT NULL,
  as_of        date NOT NULL,
  value_ppbsf  numeric,
  model_version text,
  PRIMARY KEY (bbl, as_of)
);

-- ---------- MVP v1 (2026-11-19): structure comps, structure multiples by NTA, NTA adjacency ----------
-- Idempotent: safe to re-run on a live database (adds only what is missing).
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS is_synthetic boolean NOT NULL DEFAULT false;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS fit_weight numeric NOT NULL DEFAULT 1.0;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS comp_metric_value numeric;   -- AR: price; GL: implied year-1 rent
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS comp_metric_sf numeric;      -- AR: rights SF; GL: lot BSF
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS engine_base_ppbsf numeric;   -- fee base $/BSF as of deal_date (calibration)
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS lot_bsf numeric;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS zonedist1 text;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS max_far numeric;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS subway_dist_m numeric;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS mih text;
ALTER TABLE structure_comps ADD COLUMN IF NOT EXISTS detail jsonb NOT NULL DEFAULT '{}';
CREATE UNIQUE INDEX IF NOT EXISTS structure_comps_source_ref ON structure_comps (source_ref);
CREATE INDEX IF NOT EXISTS structure_comps_lookup ON structure_comps (structure, is_synthetic, deal_date);

CREATE TABLE IF NOT EXISTS nta_adjacency (
  nta_code  text NOT NULL,
  neighbor  text NOT NULL,
  PRIMARY KEY (nta_code, neighbor)
);
CREATE TABLE IF NOT EXISTS nta_structure_multiples (
  nta_code    text NOT NULL,
  structure   text NOT NULL CHECK (structure IN ('fee', 'ground_lease', 'air_rights')),
  multiple    numeric NOT NULL,
  prior       numeric,
  n_comps     int NOT NULL DEFAULT 0,      -- own real comps
  eff_weight  numeric,                     -- fit-weighted evidence incl. neighbors
  spread      numeric,
  run_id      int,
  updated_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (nta_code, structure)
);
CREATE TABLE IF NOT EXISTS calibration_batches (
  id          serial PRIMARY KEY,
  created_at  timestamptz NOT NULL DEFAULT now(),
  created_by  text,
  kind        text NOT NULL,               -- fee_nta / structure_nta / backfill
  summary     jsonb NOT NULL DEFAULT '{}',
  before      jsonb NOT NULL DEFAULT '{}',
  after       jsonb NOT NULL DEFAULT '{}'
);
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS source text NOT NULL DEFAULT 'batch1';
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS bldgarea numeric;
-- comp universe v2 (sales followed by an NB/DM filing)
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS lotfront numeric;
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS first_permit_date date;
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS permit_types text;
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS bldgclass_at_sale text;
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS tax_class_at_sale text;
CREATE INDEX IF NOT EXISTS dev_site_sales_permit ON dev_site_sales (first_permit_date);
-- lot profile reference tables + profiles (comp picker factors, PCA)
CREATE TABLE IF NOT EXISTS ref_grid (cell text PRIMARY KEY, stats jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS ref_points (id serial PRIMARY KEY, kind text NOT NULL, lat double precision, lon double precision);
CREATE INDEX IF NOT EXISTS ref_points_ll ON ref_points (lat, lon);
CREATE TABLE IF NOT EXISTS ref_precinct_crime (precinct text PRIMARY KEY, felonies int, km2 numeric, felonies_per_km2 numeric, year int);
CREATE TABLE IF NOT EXISTS ref_edesig (bbl text PRIMARY KEY, hazmat boolean, air boolean, noise boolean);
CREATE TABLE IF NOT EXISTS ref_acs_tract (tract text PRIMARY KEY, vars jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS lot_profiles (
  bbl        text PRIMARY KEY,
  vec        real[] NOT NULL,       -- factors in profile_vocab.json column order
  pcs        real[],                -- PCA scores (model_store/lot_pca.json)
  version    text,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- 2026-12-03 improvement run: junk-sale cleanup, NTA centroids for distance-weighted multiples, multiple uncertainty
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS exclude_reason text;
ALTER TABLE nta_2020 ADD COLUMN IF NOT EXISTS lat double precision;
ALTER TABLE nta_2020 ADD COLUMN IF NOT EXISTS lon double precision;
ALTER TABLE nta_multiples ADD COLUMN IF NOT EXISTS se numeric;
ALTER TABLE nta_structure_multiples ADD COLUMN IF NOT EXISTS se numeric;

-- ---------------------------------------------------------------- "Who to call" (2026-12-10)
-- Announced development site sales with their brokers (seed CSV + scraped press releases), matched to a seller's lot.
CREATE TABLE IF NOT EXISTS broker_deals (
  id             serial PRIMARY KEY,
  source_url     text UNIQUE NOT NULL,
  source         text NOT NULL,          -- domain the deal came from
  origin         text NOT NULL,          -- seed_csv | article | search_snippet
  address        text,
  borough        text,
  neighborhood   text,
  broker_firm    text,
  named_brokers  text,
  sale_price     numeric,
  price_per_bsf  numeric,
  ppb_basis      text,                   -- reported | computed
  buildable_sf   numeric,
  lot_sf         numeric,
  zoning         text,
  announced      date,
  notes          text,
  bbl            text,
  lat            double precision,
  lon            double precision,
  nta_code       text,
  usable         boolean NOT NULL DEFAULT true,
  raw            jsonb,
  updated_at     timestamptz NOT NULL DEFAULT now()
);
-- Appraisal and environmental firms (researched list), matched by borough and site traits.
CREATE TABLE IF NOT EXISTS professionals (
  id            serial PRIMARY KEY,
  kind          text NOT NULL,           -- appraiser | environmental
  firm          text NOT NULL,
  website       text,
  phone         text,                    -- public office line only
  office        text,
  boroughs      text[],
  specialties   text[],
  evidence      text,                    -- what shows the firm does this work
  evidence_url  text,
  updated_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (kind, firm)
);
-- ---------- broker referrals (2026-12-14) ----------
-- Monthly bids for the paid broker slots (engines/brokers.py). Group 1: a place among the three shown. Group 2: the top spot among the three. demo rows are made up and only used on the demo page.
CREATE TABLE IF NOT EXISTS broker_bids (
  firm         text NOT NULL,            -- spelled as in broker_deals.broker_firm
  grp          int NOT NULL CHECK (grp IN (1, 2)),
  monthly_bid  numeric NOT NULL,
  demo         boolean NOT NULL DEFAULT false,
  assume_fit   boolean NOT NULL DEFAULT false,   -- demo only: treated as in the first ten for the site
  active       boolean NOT NULL DEFAULT true,
  updated_at   timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (firm, grp, demo),
  CHECK (demo OR NOT assume_fit)
);
INSERT INTO broker_bids (firm, grp, monthly_bid, demo, assume_fit) VALUES
  ('Invictus Property Advisors', 1, 650, true, true), ('BKREA', 1, 600, true, false), ('Ariel Property Advisors', 1, 450, true, false),
  ('SERHANT.', 2, 800, true, false), ('Invictus Property Advisors', 2, 750, true, false), ('GFI Realty Services', 2, 550, true, false) ON CONFLICT DO NOTHING;
-- What sellers saw and clicked, once per valuation: the record a referral or placement fee is based on. No seller details are sent to a firm.
CREATE TABLE IF NOT EXISTS broker_referrals (
  id            serial PRIMARY KEY,
  valuation_id  int NOT NULL REFERENCES valuations(id) ON DELETE CASCADE,
  firm          text NOT NULL,
  event         text NOT NULL,          -- shown | website | call
  slot          int,                    -- 1 to 3, as shown
  sponsored     boolean NOT NULL DEFAULT false,
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (valuation_id, firm, event)
);
-- NYC OER cleanup projects (NYC Open Data 3279-pp7v): nearby environmental work shown next to the environmental firms.
CREATE TABLE IF NOT EXISTS oer_sites (
  oer_numbers   text PRIMARY KEY,
  project_name  text,
  bbl           text,
  borough       text,
  program       text,
  phase         text,
  status        text,
  doc_url       text,
  lat           double precision,
  lon           double precision
);

-- Land value model (2026-12-14, engines/land.py): what each comp looked like when it sold, and every building sale since 2010
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_asis real;        -- log as-is building value per buildable SF
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_city real;        -- log city market value per buildable SF
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_fund real;        -- log $/BSF its own facts suggested, from a model trained on earlier sales only
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS built_ratio real;   -- floor area standing / buildable SF
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_pcs real[];      -- the lot's profile components (lot_pca.json)
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_fund_short real;  -- the same from the short memory copy of the model
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_own real;         -- log $/BSF of the lot's own previous sale
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS own_years real;     -- years between that sale and this one
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS homes real;         -- homes on the lot when it sold
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS odd_price boolean DEFAULT false;  -- price far from the 15 most similar earlier sales: not used as a comp
ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_site real[];     -- the sale's evidence inputs, saved for step 2
CREATE TABLE IF NOT EXISTS building_sales (bbl text, boro char(1), d date, price bigint, lpsf real, cls text, lat real, lon real);
CREATE INDEX IF NOT EXISTS building_sales_bbl ON building_sales (bbl);
CREATE INDEX IF NOT EXISTS building_sales_near ON building_sales (boro, cls, d);
