-- ============================================================
-- ETL/ELT PIPELINE FUNCTIONS
-- PostgreSQL-based ETL engine for RAG Data Warehouse
-- ============================================================

-- ============================================================
-- UTILITY FUNCTIONS
-- ============================================================

-- Function: Log ETL step
CREATE OR REPLACE FUNCTION etl.log_step(
    pipeline_name VARCHAR(100),
    step_name VARCHAR(100),
    status VARCHAR(20),
    rows_processed INTEGER DEFAULT 0,
    error_message TEXT DEFAULT NULL
)
RETURNS void AS $$
BEGIN
    INSERT INTO staging.data_quality_log (table_name, check_type, check_value, passed, error_message)
    VALUES (
        pipeline_name,
        step_name,
        jsonb_build_object(
            'status', status,
            'rows_processed', rows_processed,
            'timestamp', NOW()
        ),
        status = 'success',
        error_message
    );
END;
$$ LANGUAGE plpgsql;

-- Function: Compute document quality score
CREATE OR REPLACE FUNCTION transform.compute_quality_score(
    content TEXT,
    min_length INTEGER DEFAULT 100
)
RETURNS DECIMAL(5,2) AS $$
DECLARE
    score DECIMAL(5,2);
    char_count INTEGER;
    word_count INTEGER;
    avg_word_len DECIMAL;
    has_special BOOLEAN;
BEGIN
    char_count := LENGTH(content);
    word_count := array_length(string_to_array(content, ' '), 1);

    IF word_count = 0 OR word_count IS NULL THEN
        RETURN 0.0;
    END IF;

    avg_word_len := char_count::DECIMAL / word_count;

    -- Base score from completeness (length vs minimum)
    score := LEAST(char_count::DECIMAL / min_length * 50, 50);

    -- Word length appropriateness (3-10 chars is ideal)
    IF avg_word_len BETWEEN 3 AND 10 THEN
        score := score + 25;
    ELSIF avg_word_len > 10 THEN
        score := score + 15;
    ELSE
        score := score + 5;
    END IF;

    -- Content quality indicators
    IF content ~ '[A-Z]' THEN score := score + 10; END IF; -- Has uppercase
    IF content ~ '[0-9]' THEN score := score + 5; END IF;  -- Has numbers
    IF content ~ '[.,;:!?]' THEN score := score + 10; END IF; -- Has punctuation

    RETURN LEAST(score, 100.00);
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- ============================================================
-- EXTRACT FUNCTIONS
-- ============================================================

-- Function: Extract text from various file types
CREATE OR REPLACE FUNCTION etl.extract_text_content(
    file_path VARCHAR(500),
    file_type VARCHAR(50)
)
RETURNS TEXT AS $$
DECLARE
    content TEXT;
BEGIN
    -- For demo, read file content directly
    -- In production, this would integrate with document processors
    content := NULL;

    -- Handle by file type
    IF file_type = 'txt' OR file_type = 'csv' THEN
        -- Read as plain text
        BEGIN
            -- Use pg_read_file for server-side files
            content := pg_read_file(file_path);
        EXCEPTION WHEN OTHERS THEN
            content := NULL;
        END;
    END IF;

    -- JSON files
    IF file_type = 'json' THEN
        BEGIN
            content := jsonb_extract_path(
                jsonb_read_file(file_path)::jsonb,
                'content'
            )::TEXT;
        EXCEPTION WHEN OTHERS THEN
            content := NULL;
        END;
    END IF;

    RETURN content;
END;
$$ LANGUAGE plpgsql;

-- ============================================================
-- TRANSFORM FUNCTIONS
-- ============================================================

-- Function: Clean and normalize text content
CREATE OR REPLACE FUNCTION transform.clean_content(
    raw_content TEXT
)
RETURNS TEXT AS $$
DECLARE
    cleaned TEXT;
BEGIN
    IF raw_content IS NULL THEN
        RETURN NULL;
    END IF;

    -- Remove multiple whitespace
    cleaned := regexp_replace(raw_content, '\s+', ' ', 'g');

    -- Remove control characters except newlines and tabs
    cleaned := regexp_replace(cleaned, '[\x00-\x09\x0B\x0C\x0E-\x1F\x7F]', '', 'g');

    -- Normalize line endings
    cleaned := regexp_replace(cleaned, '\r\n|\r', '\n', 'g');

    -- Trim whitespace
    cleaned := TRIM(cleaned);

    RETURN cleaned;
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- Function: Extract title from content
CREATE OR REPLACE FUNCTION transform.extract_title(
    content TEXT,
    file_name VARCHAR(500)
)
RETURNS VARCHAR(500) AS $$
DECLARE
    title VARCHAR(500);
    first_line TEXT;
BEGIN
    -- Try first non-empty line as title
    first_line := SPLIT_PART(content, E'\n', 1);
    first_line := TRIM(first_line);

    -- If first line is too long or empty, use filename
    IF LENGTH(first_line) > 0 AND LENGTH(first_line) <= 200 THEN
        title := first_line;
    ELSE
        -- Extract from filename
        title := regexp_replace(file_name, '\.[^.]*$', '', 1);
        title := regexp_replace(title, '_', ' ', 'g');
        title := INITCAP(title);
    END IF;

    RETURN LEFT(title, 500);
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- Function: Detect language (simplified)
CREATE OR REPLACE FUNCTION transform.detect_language(
    content TEXT
)
RETURNS VARCHAR(10) AS $$
BEGIN
    -- Simplified language detection based on character patterns
    IF content ~ '[А-Яа-яЁё]' THEN RETURN 'ru'; END IF;
    IF content ~ '[一-龯]' THEN RETURN 'zh'; END IF;
    IF content ~ '[ぁ-んァ-ン]' THEN RETURN 'ja'; END IF;
    IF content ~ '[가-힣]' THEN RETURN 'ko'; END IF;
    IF content ~ '[א-ת]' THEN RETURN 'he'; END IF;
    IF content ~ '[а-яА-Я]' THEN RETURN 'ru'; END IF;

    -- Default to English for Latin script
    RETURN 'en';
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- ============================================================
-- LOAD FUNCTIONS
-- ============================================================

-- Function: Load document to staging
CREATE OR REPLACE FUNCTION etl.load_to_staging(
    p_source_file VARCHAR(500),
    p_file_type VARCHAR(50),
    p_file_size BIGINT,
    p_raw_content TEXT,
    p_metadata JSONB DEFAULT '{}'::JSONB
)
RETURNS UUID AS $$
DECLARE
    v_id UUID;
BEGIN
    INSERT INTO staging.documents (
        source_file, file_type, file_size_bytes, raw_content, metadata, checksum, status
    ) VALUES (
        p_source_file,
        p_file_type,
        p_file_size,
        p_raw_content,
        p_metadata,
        md5(p_raw_content::TEXT),
        'pending'
    ) RETURNING id INTO v_id;

    RETURN v_id;
END;
$$ LANGUAGE plpgsql;

-- Function: Validate staged document
CREATE OR REPLACE FUNCTION etl.validate_staged_document(p_id UUID)
RETURNS BOOLEAN AS $$
DECLARE
    v_content TEXT;
    v_checksum VARCHAR(64);
BEGIN
    SELECT raw_content, checksum INTO v_content, v_checksum
    FROM staging.documents
    WHERE id = p_id;

    -- Check content exists
    IF v_content IS NULL OR LENGTH(v_content) = 0 THEN
        UPDATE staging.documents SET status = 'error' WHERE id = p_id;
        RETURN FALSE;
    END IF;

    -- Verify checksum
    IF md5(v_content::TEXT) != v_checksum THEN
        UPDATE staging.documents SET status = 'error' WHERE id = p_id;
        RETURN FALSE;
    END IF;

    UPDATE staging.documents SET status = 'validated' WHERE id = p_id;
    RETURN TRUE;
END;
$$ LANGUAGE plpgsql;

-- Function: Transform and load to transform layer
CREATE OR REPLACE FUNCTION etl.transform_document(p_staging_id UUID)
RETURNS UUID AS $$
DECLARE
    v_staging RECORD;
    v_transform_id UUID;
    v_cleaned TEXT;
    v_title VARCHAR(500);
    v_language VARCHAR(10);
    v_quality DECIMAL(5,2);
BEGIN
    -- Fetch from staging
    SELECT * INTO v_staging FROM staging.documents WHERE id = p_staging_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Staging document not found: %', p_staging_id;
    END IF;

    -- Clean content
    v_cleaned := transform.clean_content(v_staging.raw_content);

    -- Extract title
    v_title := transform.extract_title(v_cleaned, v_staging.source_file);

    -- Detect language
    v_language := transform.detect_language(v_cleaned);

    -- Compute quality score
    v_quality := transform.compute_quality_score(v_cleaned);

    -- Insert into transform layer
    INSERT INTO transform.documents (
        staging_id, source_file, file_type, title,
        cleaned_content, language, char_count, word_count, quality_score, transform_status
    ) VALUES (
        p_staging_id, v_staging.source_file, v_staging.file_type, v_title,
        v_cleaned, v_language, LENGTH(v_cleaned),
        array_length(string_to_array(v_cleaned, ' '), 1),
        v_quality, 'completed'
    ) RETURNING id INTO v_transform_id;

    -- Update staging status
    UPDATE staging.documents SET status = 'processed' WHERE id = p_staging_id;

    RETURN v_transform_id;
END;
$$ LANGUAGE plpgsql;

-- Function: Update warehouse dimension
CREATE OR REPLACE FUNCTION warehouse.load_dim_document(p_transform_id UUID)
RETURNS void AS $$
DECLARE
    v_doc RECORD;
BEGIN
    SELECT * INTO v_doc FROM transform.documents WHERE id = p_transform_id;

    -- Check if exists and update, or insert new
    UPDATE warehouse.dim_document
    SET
        source_file = v_doc.source_file,
        file_type = v_doc.file_type,
        title = v_doc.title,
        language = v_doc.language,
        char_count = v_doc.char_count,
        word_count = v_doc.word_count,
        quality_score = v_doc.quality_score,
        valid_to = NOW(),
        is_active = false
    WHERE source_file = v_doc.source_file AND is_active = true;

    -- Insert new active version
    INSERT INTO warehouse.dim_document (
        source_file, file_type, title, language,
        char_count, word_count, quality_score, is_active
    ) VALUES (
        v_doc.source_file, v_doc.file_type, v_doc.title, v_doc.language,
        v_doc.char_count, v_doc.word_count, v_doc.quality_score, true
    );
END;
$$ LANGUAGE plpgsql;

-- ============================================================
-- PIPELINE ORCHESTRATION FUNCTIONS
-- ============================================================

-- Function: Run complete ETL pipeline for a document
CREATE OR REPLACE FUNCTION etl.run_document_pipeline(p_staging_id UUID)
RETURNS JSONB AS $$
DECLARE
    result JSONB;
    validated BOOLEAN;
    transform_id UUID;
BEGIN
    result := jsonb_build_object(
        'staging_id', p_staging_id,
        'steps', jsonb_build_array()
    );

    -- Step 1: Validate
    validated := etl.validate_staged_document(p_staging_id);
    result := jsonb_set(result, '{steps}',
        (result->'steps') || jsonb_build_array(
            jsonb_build_object('step', 'validate', 'status', CASE WHEN validated THEN 'success' ELSE 'failed' END)
        )
    );

    IF NOT validated THEN
        result := jsonb_set(result, '{success}', 'false');
        RETURN result;
    END IF;

    -- Step 2: Transform
    BEGIN
        transform_id := etl.transform_document(p_staging_id);
        result := jsonb_set(result, '{steps}',
            (result->'steps') || jsonb_build_array(
                jsonb_build_object('step', 'transform', 'status', 'success', 'transform_id', transform_id)
            )
        );
    EXCEPTION WHEN OTHERS THEN
        result := jsonb_set(result, '{steps}',
            (result->'steps') || jsonb_build_array(
                jsonb_build_object('step', 'transform', 'status', 'failed', 'error', SQLERRM)
            )
        );
        result := jsonb_set(result, '{success}', 'false');
        RETURN result;
    END;

    -- Step 3: Load to warehouse
    BEGIN
        PERFORM warehouse.load_dim_document(transform_id);
        result := jsonb_set(result, '{steps}',
            (result->'steps') || jsonb_build_array(
                jsonb_build_object('step', 'warehouse_load', 'status', 'success')
            )
        );
    EXCEPTION WHEN OTHERS THEN
        result := jsonb_set(result, '{steps}',
            (result->'steps') || jsonb_build_array(
                jsonb_build_object('step', 'warehouse_load', 'status', 'failed', 'error', SQLERRM)
            )
        );
    END;

    result := jsonb_set(result, '{success}', 'true');
    result := jsonb_set(result, '{transform_id}', to_jsonb(transform_id));

    RETURN result;
END;
$$ LANGUAGE plpgsql;

-- Function: Batch process documents
CREATE OR REPLACE FUNCTION etl.batch_process_staged(batch_size INTEGER DEFAULT 100)
RETURNS JSONB AS $$
DECLARE
    v_ids UUID[];
    v_result JSONB;
    v_success_count INTEGER := 0;
    v_fail_count INTEGER := 0;
BEGIN
    -- Get pending documents
    SELECT ARRAY_AGG(id) INTO v_ids
    FROM staging.documents
    WHERE status = 'validated'
    LIMIT batch_size;

    -- Process each
    FOR i IN 1..array_length(v_ids, 1) LOOP
        BEGIN
            SELECT * INTO v_result FROM etl.run_document_pipeline(v_ids[i]);
            IF v_result->>'success' = 'true' THEN
                v_success_count := v_success_count + 1;
            ELSE
                v_fail_count := v_fail_count + 1;
            END IF;
        EXCEPTION WHEN OTHERS THEN
            v_fail_count := v_fail_count + 1;
        END;
    END LOOP;

    RETURN jsonb_build_object(
        'processed', v_success_count + v_fail_count,
        'success', v_success_count,
        'failed', v_fail_count
    );
END;
$$ LANGUAGE plpgsql;