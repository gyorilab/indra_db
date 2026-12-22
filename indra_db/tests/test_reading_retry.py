from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from indra_db.cli.reading import BulkAwsReadingManager
from indra_db.reading.read_db import DatabaseReader, DatabaseReadingData


class FakeReading:
    reader_class = SimpleNamespace(name='SPARSER')
    reader_version = 'test-version'

    def __init__(self, tcid, reading):
        self.tcid = tcid
        self.reading = reading

    def make_tuple(self, batch_id):
        return self.tcid, batch_id, self.reading


def test_empty_result_is_distinct_from_failed_reading():
    reader_class = SimpleNamespace(name='SPARSER')
    failed = DatabaseReadingData(
        1, reader_class, 'test-version', 'json', None
    )
    empty = DatabaseReadingData(
        2, reader_class, 'test-version', 'json', {}
    )

    assert failed.zip_content() == b''
    assert empty.zip_content() != b''


def test_null_readings_are_not_stored():
    db = MagicMock()
    db.make_copy_batch_id.return_value = 123
    db_reader = object.__new__(DatabaseReader)
    db_reader.reader = SimpleNamespace(name='SPARSER')
    db_reader.new_readings = [
        FakeReading(1, None),
        FakeReading(2, {'events': []})
    ]
    db_reader._db = db
    db_reader.starts = {}
    db_reader.stops = {}

    with patch('indra_db.reading.read_db.gatherer.add'):
        db_reader.dump_readings_to_db()

    rows = db.copy_push.call_args.args[1]
    assert rows == [(2, 123, {'events': []})]


def test_null_readings_are_retried_once():
    manager = BulkAwsReadingManager(['SPARSER'], retry_null=True)
    first_submission = MagicMock()
    retry_submission = MagicMock()
    manager._submit_reading = MagicMock(
        side_effect=[first_submission, retry_submission]
    )
    manager._record_reader_versions = MagicMock(
        side_effect=['test-version', 'test-version']
    )
    manager._get_unread_tcids = MagicMock(
        side_effect=[{2, 3}, {3}]
    )

    assert manager._run_reading(MagicMock(), {1, 2, 3}, 'SPARSER')
    assert manager._submit_reading.call_count == 2
    assert manager._submit_reading.call_args_list[1].args[:2] == (
        {2, 3}, 'SPARSER'
    )
    assert manager._submit_reading.call_args_list[1].kwargs == {
        'suffix': 'retry_null',
        'read_mode': 'all'
    }
