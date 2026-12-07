import unittest

from src.rag_engine import ERDocsRAG


class TestERDocsRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = ERDocsRAG()

    def test_both_pdfs_indexed(self):
        files = set(self.rag.meta.get("source_files", []))
        self.assertIn("er-curriculum-syllabus.pdf", files)
        self.assertIn("b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf", files)
        self.assertGreater(self.rag.meta["total_chunks"], 500)
        self.assertGreater(self.rag.meta["total_courses"], 70)

    def test_passing_criteria_and_grading(self):
        res = self.rag.answer_question("What are the passing criteria and grading scale for B.Tech ER?")
        self.assertTrue(res["in_scope"])
        ans = res["answer"].lower()
        self.assertTrue("40%" in ans or "50%" in ans or "cgpa" in ans or "grade" in ans)

    def test_total_credits_and_activity_points(self):
        res = self.rag.answer_question("How many total credits and activity points are required for B.Tech ER?")
        self.assertTrue(res["in_scope"])
        ans = res["answer"]
        self.assertTrue("170" in ans or "100" in ans or "activity" in ans.lower())

    def test_semester4_curriculum_query(self):
        res = self.rag.answer_question("List Semester 4 courses and credits")
        self.assertTrue(res["in_scope"])
        ans = res["answer"]
        self.assertTrue("24ERT401" in ans or "24ERT402" in ans)

    def test_course_module_retrieval(self):
        res = self.rag.answer_question("What is the Module 3 syllabus for 24ERT402 Signals & Systems?")
        self.assertTrue(res["in_scope"])
        ans = res["answer"].lower()
        self.assertIn("24ert402", ans)
        self.assertIn("module iii", ans)

    def test_course_title_lookup_without_code(self):
        res = self.rag.answer_question("What are the textbooks for Data Structures and Algorithms?")
        self.assertTrue(res["in_scope"])
        self.assertIn("24ERP304", res["answer"])

    def test_minor_or_honours_lookup(self):
        res = self.rag.answer_question("What is the syllabus of 24EEM309 Electrical Energy Systems?")
        self.assertTrue(res["in_scope"])
        self.assertIn("24EEM309", res["answer"])

        res_rules = self.rag.answer_question("How do Minor and Honours work?")
        self.assertTrue(res_rules["in_scope"])
        self.assertIn("20 credits", res_rules["answer"])

    def test_open_electives_concise(self):
        res = self.rag.answer_question("Open electives")
        self.assertTrue(res["in_scope"])
        ans = res["answer"]
        for code in ("24EEO714", "24EEO812", "24EEO822", "24EEO813", "24EEO823"):
            self.assertIn(code, ans)
        self.assertNotIn("### Match 1", ans)

    def test_out_of_scope_refusal(self):
        res = self.rag.answer_question("What is the syllabus for MBBS human anatomy and today's weather in Tokyo?")
        self.assertFalse(res["in_scope"])
        self.assertIn("could not find", res["answer"].lower())


if __name__ == "__main__":
    unittest.main()
