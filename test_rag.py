import unittest

from rag import build_prompt, parse_feed, search

PAPERS = [
    {"title": "EEG decoding", "abstract": "Motor imagery for brain computer interfaces.", "url": "u1"},
    {"title": "Mouse MRI", "abstract": "Deformation based morphometry of mouse brains.", "url": "u2"},
]


class RagTests(unittest.TestCase):
    def test_ranks_relevant_paper_first(self):
        self.assertEqual(search("motor imagery EEG", PAPERS)[0]["url"], "u1")

    def test_no_overlap_returns_nothing(self):
        self.assertEqual(search("quantum chromodynamics", PAPERS), [])
        self.assertEqual(search("anything", []), [])

    def test_parses_feed(self):
        xml = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>x</id>'
               '<title>A\n  title</title><summary>Text</summary></entry></feed>')
        self.assertEqual(parse_feed(xml), [{"title": "A title", "abstract": "Text", "url": "x"}])

    def test_prompt_numbers_sources(self):
        self.assertIn("[2] Mouse MRI", build_prompt("q", PAPERS))


if __name__ == "__main__":
    unittest.main()
