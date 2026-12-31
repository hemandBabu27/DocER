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

    def test_s3_course_queries_return_same_canonical_table(self):
        queries = ("S3 courses", "S3 credits", "total courses in S3")
        answers = [self.rag.answer_question(q) for q in queries]
        self.assertTrue(all(result["in_scope"] for result in answers))
        self.assertEqual(answers[0]["answer"], answers[1]["answer"])
        self.assertEqual(answers[1]["answer"], answers[2]["answer"])
        for code in (
            "24EEM310", "24ERJ303", "24ERP304", "24ERT305",
            "24ESP307", "24EST332", "24HUT310", "24MAP301",
        ):
            self.assertIn(code, answers[0]["answer"])
        self.assertIn("**S3 courses listed in syllabus.md:**", answers[0]["answer"])
        self.assertIn("| Course code | Course name |", answers[0]["answer"])

    def test_followup_question_inherits_course_context(self):
        history = [{"role": "user", "content": "What is 24ERT402?"}]
        resolved = self.rag.resolve_followup_query("What about module 2?", history)
        self.assertIn("24ERT402", resolved)
        self.assertIn("module 2", resolved.lower())

    def test_followup_new_semester_replaces_previous_semester(self):
        history = [{"role": "user", "content": "List S3 courses"}]
        resolved = self.rag.resolve_followup_query("What about S4?", history)
        intent = self.rag.parse_query_intent(resolved)
        self.assertEqual(intent["semesters"], ["S4"])

    def test_natural_language_semester_count_question_is_recognized(self):
        intent = self.rag.parse_query_intent("How many courses are in the third semester?")
        self.assertEqual(intent["semesters"], ["S3"])

    def test_s6_course_list_is_filtered_and_title_cased(self):
        result = self.rag.answer_question("List S6 courses")
        self.assertTrue(result["in_scope"])
        for code in (
            "24EEM609", "24ERE625", "24ERE664", "24ERP601",
            "24ERP602", "24ERT603", "24ESP608", "24SPJ607",
        ):
            self.assertIn(code, result["answer"])
        self.assertIn("Renewable And Distributed Energy Systems", result["answer"])
        self.assertIn("| Course code | Course name |", result["answer"])
        self.assertNotIn("Category", result["answer"])
        self.assertNotIn("L-T-P-J-S-C", result["answer"])

    def test_unknown_topic_is_refused(self):
        result = self.rag.answer_question("Explain MBBS human anatomy")
        self.assertFalse(result["in_scope"])
        self.assertIn("could not find", result["answer"].lower())


if __name__ == "__main__":
    unittest.main()
