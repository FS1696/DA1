CREATE EXTENSION IF NOT EXISTS timescaledb;

-- -----------------------------------------------------------------------------
-- stocks: metadata các mã được theo dõi. Pipeline nạp/đồng bộ từ config (TICKERS
-- và TICKER_PROFILES) khi bắt đầu mỗi lượt chạy, nên không nạp sẵn ở đây.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS stocks (
    ticker       VARCHAR(10)  PRIMARY KEY,
    company_name VARCHAR(255),
    exchange     VARCHAR(20),
    industry     VARCHAR(100),
    is_active    BOOLEAN      NOT NULL DEFAULT TRUE
);

-- -----------------------------------------------------------------------------
-- stock_prices: OHLCV ngày đã chuẩn hóa, hypertable theo trading_date.
-- Các CHECK lặp lại quy tắc chất lượng dữ liệu (mục 5.2) ở mức CSDL.
-- Mọi ràng buộc UNIQUE của hypertable phải chứa cột phân vùng trading_date.
-- source và fetched_at là cột bắt buộc, không có giá trị mặc định: Collector gắn,
-- Preprocessing loại dòng thiếu hoặc sai, và CSDL không tự điền thay thế.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS stock_prices (
    ticker       VARCHAR(10)   NOT NULL,
    trading_date DATE          NOT NULL,
    open         NUMERIC(18,4) NOT NULL,
    high         NUMERIC(18,4) NOT NULL,
    low          NUMERIC(18,4) NOT NULL,
    close        NUMERIC(18,4) NOT NULL,
    volume       BIGINT        NOT NULL,
    source       VARCHAR(30)   NOT NULL,
    fetched_at   TIMESTAMPTZ   NOT NULL,
    CONSTRAINT uq_stock_prices_ticker_date UNIQUE (ticker, trading_date),
    CONSTRAINT ck_stock_prices_positive_price
        CHECK (open > 0 AND high > 0 AND low > 0 AND close > 0),
    CONSTRAINT ck_stock_prices_ohlc_range
        CHECK (high >= low AND high >= open AND high >= close
               AND low <= open AND low <= close),
    CONSTRAINT ck_stock_prices_volume CHECK (volume >= 0)
);

SELECT create_hypertable('stock_prices', 'trading_date', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_stock_prices_ticker_date
    ON stock_prices (ticker, trading_date DESC);

-- -----------------------------------------------------------------------------
-- technical_indicators: chỉ báo tính trên OHLCV. Giá trị chưa đủ dữ liệu khởi tạo
-- là NULL (không phải NaN: NUMERIC của PostgreSQL lưu được NaN, cần đổi NaN thành
-- NULL trước khi ghi). Tên cột gắn với chu kỳ 20/50/14/20 của bộ quy tắc v1.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS technical_indicators (
    ticker         VARCHAR(10)   NOT NULL,
    trading_date   DATE          NOT NULL,
    ma20           NUMERIC(18,4),
    ma50           NUMERIC(18,4),
    rsi14          NUMERIC(10,4),
    macd           NUMERIC(18,6),
    macd_signal    NUMERIC(18,6),
    macd_histogram NUMERIC(18,6),
    volume_ma20    NUMERIC(20,2),
    rule_version   VARCHAR(20)   NOT NULL,
    CONSTRAINT uq_technical_indicators_ticker_date_rule
        UNIQUE (ticker, trading_date, rule_version)
);

-- -----------------------------------------------------------------------------
-- wyckoff_events: sự kiện candidate và bằng chứng (mục 8). Chỉ có bốn loại sự kiện;
-- pivot không phải sự kiện nên không ghi vào bảng này. event_date luôn là ngày T mà
-- điều kiện xuất hiện, không bao giờ là pivot_date hay confirmed_at (các mốc này, nếu
-- cần, nằm trong evidence). Sự kiện chỉ phát sinh khi range hợp lệ nên support và
-- resistance luôn có và support < resistance.
-- Khi tính lại một khoảng ngày: xóa/thay thế event cũ trong đúng khoảng và đúng
-- rule_version, cùng transaction.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS wyckoff_events (
    ticker       VARCHAR(10)   NOT NULL,
    event_date   DATE          NOT NULL,
    event_type   VARCHAR(30)   NOT NULL,
    support      NUMERIC(18,4) NOT NULL,
    resistance   NUMERIC(18,4) NOT NULL,
    volume_ratio NUMERIC(12,4),
    evidence     JSONB         NOT NULL DEFAULT '{}'::jsonb,
    rule_version VARCHAR(20)   NOT NULL,
    CONSTRAINT uq_wyckoff_events_ticker_date_type_rule
        UNIQUE (ticker, event_date, event_type, rule_version),
    CONSTRAINT ck_wyckoff_events_type
        CHECK (event_type IN ('SPRING_CANDIDATE', 'SOS_CANDIDATE',
                              'UTAD_CANDIDATE', 'SOW_CANDIDATE')),
    CONSTRAINT ck_wyckoff_events_range CHECK (support < resistance)
);

-- -----------------------------------------------------------------------------
-- signal_results: điểm tổng hợp và lý do (mục 9). total_score nằm trong khoảng
-- -7..+7 theo trọng số v1 và là NULL khi nhãn là INSUFFICIENT_DATA (không tính
-- điểm). Khi sửa quy tắc phải tăng rule_version rồi lưu kết quả mới dưới phiên bản mới.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS signal_results (
    ticker           VARCHAR(10)  NOT NULL,
    trading_date     DATE         NOT NULL,
    total_score      SMALLINT,
    component_scores JSONB        NOT NULL DEFAULT '{}'::jsonb,
    signal_label     VARCHAR(30)  NOT NULL,
    reasons          JSONB        NOT NULL DEFAULT '[]'::jsonb,
    rule_version     VARCHAR(20)  NOT NULL,
    CONSTRAINT uq_signal_results_ticker_date_rule
        UNIQUE (ticker, trading_date, rule_version),
    CONSTRAINT ck_signal_results_label
        CHECK (signal_label IN ('BULLISH_WATCH', 'BEARISH_RISK', 'NEUTRAL',
                                'INSUFFICIENT_DATA'))
);

-- -----------------------------------------------------------------------------
-- alerts: lịch sử gửi Telegram và chống gửi lặp (mục 6.1, 9.3).
-- dedup_key cảnh báo riêng:  ticker|trading_date|STOCK_SIGNAL|rule_version
-- dedup_key bản tin cuối ngày: DAILY_SUMMARY|session_date|rule_version
-- ticker là NULL cho bản tin tổng hợp. PENDING và FAILED với cùng dedup_key được
-- tiếp tục retry ở lượt chạy sau; chỉ SENT mới được coi là đã gửi xong.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS alerts (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticker              VARCHAR(10),
    trading_date        DATE         NOT NULL,
    alert_type          VARCHAR(30)  NOT NULL,
    dedup_key           VARCHAR(120) NOT NULL,
    status              VARCHAR(10)  NOT NULL,
    message             TEXT         NOT NULL,
    attempt_count       SMALLINT     NOT NULL DEFAULT 0,
    telegram_message_id BIGINT,
    sent_at             TIMESTAMPTZ,
    error_message       TEXT,
    CONSTRAINT uq_alerts_dedup_key UNIQUE (dedup_key),
    CONSTRAINT ck_alerts_status CHECK (status IN ('PENDING', 'SENT', 'FAILED'))
);

-- -----------------------------------------------------------------------------
-- pipeline_runs: mỗi lượt chạy có một bản ghi riêng, kể cả khi có lỗi (mục 6.1).
-- status kết thúc: SUCCESS, PARTIAL, FAILED, NO_NEW_SESSION. Giá trị trong lúc đang
-- chạy do services/pipeline.py quy định nên không ràng buộc ở đây.
-- tickers_ok/tickers_failed là số mã; tên các mã lỗi ghi trong error_summary.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    started_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at    TIMESTAMPTZ,
    status         VARCHAR(20) NOT NULL,
    session_date   DATE,
    tickers_ok     INTEGER     NOT NULL DEFAULT 0,
    tickers_failed INTEGER     NOT NULL DEFAULT 0,
    error_summary  TEXT
);

-- -----------------------------------------------------------------------------
-- Ghi chú quy ước dữ liệu để người đọc CSDL không phải đoán.
-- -----------------------------------------------------------------------------
COMMENT ON TABLE stock_prices IS
    'OHLCV ngày. Giá tính theo nghìn đồng (25.50 là 25.500 đồng), là giá điều chỉnh theo sự kiện quyền theo hồ sơ Vnstock v6; volume là số cổ phiếu khớp. Một sự kiện quyền có thể làm đổi giá cả lịch sử của mã, khi đó cần backfill lại.';
COMMENT ON COLUMN stock_prices.trading_date IS
    'Ngày giao dịch theo giờ thị trường (Asia/Ho_Chi_Minh), kiểu DATE.';
COMMENT ON COLUMN stock_prices.source IS
    'Nhãn nguồn dữ liệu, ví dụ vnstock:fhsc.';
COMMENT ON COLUMN stock_prices.fetched_at IS
    'Thời điểm tải dữ liệu (TIMESTAMPTZ, lưu theo UTC), khác với ngày giao dịch.';
COMMENT ON TABLE technical_indicators IS
    'Chỉ báo kỹ thuật theo ngày; NULL nghĩa là chưa đủ dữ liệu khởi tạo. volume_ma20 tại T tính từ 20 phiên trước T, không gồm volume ngày T.';
COMMENT ON TABLE wyckoff_events IS
    'Sự kiện Wyckoff ở mức CANDIDATE, là heuristic hỗ trợ quan sát, không phải kết luận về Phase hay hành vi của tổ chức lớn.';
COMMENT ON COLUMN wyckoff_events.event_date IS
    'Ngày T khi điều kiện sự kiện xuất hiện; không phải pivot_date hay confirmed_at.';
COMMENT ON TABLE signal_results IS
    'Điểm tổng hợp, điểm từng thành phần và lý do của từng mã theo ngày và rule_version.';
COMMENT ON COLUMN alerts.dedup_key IS
    'Khóa chống gửi lặp; xem định dạng ở chú thích đầu bảng trong init.sql.';
COMMENT ON COLUMN pipeline_runs.session_date IS
    'Ngày giao dịch mà lượt chạy xử lý; NULL nếu chưa xác định được.';
