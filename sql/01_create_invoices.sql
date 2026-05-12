-- ============================================================
-- ActividadFinal — Esquema Supabase
-- Ejecutar en: Supabase > SQL Editor > New query
-- ============================================================

CREATE TABLE IF NOT EXISTS public.invoices (
    row_id           INTEGER PRIMARY KEY,
    order_id         TEXT,
    order_date       DATE,
    ship_mode        TEXT,
    customer_name    TEXT,
    postal_code      TEXT,
    city             TEXT,
    state            TEXT,
    country          TEXT,
    product_name     TEXT,
    sub_category     TEXT,
    category         TEXT,
    product_id       TEXT,
    quantity         INTEGER,
    unit_cost        NUMERIC(10,2),
    subtotal         NUMERIC(12,2),
    discount_pct     NUMERIC(5,2),
    discount_amount  NUMERIC(12,2),
    shipping_fee     NUMERIC(10,2),
    total            NUMERIC(12,2),
    balance_due      NUMERIC(12,2),
    customer_segment TEXT,
    product_theme    TEXT,
    source_file      TEXT,
    extracted_at     TIMESTAMPTZ DEFAULT now()
);

-- Índices para queries del dashboard
CREATE INDEX IF NOT EXISTS idx_invoices_date      ON public.invoices(order_date);
CREATE INDEX IF NOT EXISTS idx_invoices_customer  ON public.invoices(customer_name);
CREATE INDEX IF NOT EXISTS idx_invoices_category  ON public.invoices(category);
CREATE INDEX IF NOT EXISTS idx_invoices_segment   ON public.invoices(customer_segment);
CREATE INDEX IF NOT EXISTS idx_invoices_state     ON public.invoices(state);

-- RLS: lectura pública anónima para el dashboard (anon-key)
ALTER TABLE public.invoices ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "anon_read" ON public.invoices;
CREATE POLICY "anon_read" ON public.invoices
    FOR SELECT TO anon USING (true);

-- Verificar creación
SELECT
    column_name,
    data_type,
    is_nullable
FROM information_schema.columns
WHERE table_schema = 'public'
  AND table_name   = 'invoices'
ORDER BY ordinal_position;
