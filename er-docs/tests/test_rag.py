import unittest

from src.rag_engine import ERDocsRAG


class TestERDocsRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = ERDocsRAG()

    def test_only_markdown_source_is_indexed(self):
        self.assertEqual(self.rag.meta.get("source_files"), ["syllabus.md"])
        self.assertGreater(self.rag.meta.get("total_chunks", 0), 100)
        self.assertGreater(self.rag.meta.get("total_courses", 0), 30)

    def test_course_code_lookup(self):
        result = self.rag.answer_question("What is 24ERT402?")
        self.assertTrue(result["in_scope"])
        self.assertIn("24ERT402", result["answer"])
        self.assertIn("syllabus.md", result["answer"])

    def test_module_lookup(self):
        result = self.rag.answer_question("What is Module 3 for 24ERT402?")
        self.assertTrue(result["in_scope"])
        self.assertIn("24ERT402", result["answer"])
        self.assertIn("syllabus.md", result["answer"])

    def test_semester_course_list(self):
        result = self.rag.answer_question("List Semester 4 courses and credits")
        self.assertTrue(result["in_scope"])
        self.assertIn("24ERT401", result["answer"])
        self.assertIn("24ERT402", result["answer"])

    def test_unknown_topic_is_refused(self):
        result = self.rag.answer_question("Explain MBBS human anatomy")
        self.assertFalse(result["in_scope"])
        self.assertIn("could not find", result["answer"].lower())


if __name__ == "__main__":
    unittest.main()
