from zipfile import ZipFile
import uuid
from pathlib import Path

from pydantic import BaseModel, Field
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate


MODEL = "openai/gpt-oss-120b"

llm = init_chat_model(
    model=MODEL,
    model_provider="groq",
    max_tokens=2048
)


# STRUCTURED OUTPUT
class Slide(BaseModel):
    title: str = Field(description="Slide title")
    bullets: list[str] = Field(
        description="Concise key points for the slide"
    )
    speaker_notes: str = Field(
        description="Additional presenter explanation"
    )


class SlideDeck(BaseModel):
    title: str
    subtitle: str
    slides: list[Slide]


# SLIDE PLANNER
planning_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert PowerPoint presentation designer.

        Create professional, informative presentations.

        Rules:
        - Use ONLY supplied answers and retrieved documents.
        - Never invent projects, experience, skills or achievements.
        - Follow the requested TOTAL slide count.
        - The title slide is created separately by Python.
        - Therefore, generate exactly TOTAL_SLIDES minus one
          content slides.
        - Include an introduction and a conclusion.
        - Use concise bullet points.
        - Avoid excessive text.
        - Include technical details when relevant.
        - Make the presentation suitable for a professional audience.
        - Use a logical narrative.
        - Do not invent links, dates, contact details or metrics.
        """
    ),
    (
        "human",
        """
        Presentation request:
        {presentation_request}

        Original question:
        {question}

        Final validated answer:
        {final_answer}

        Retrieved documents:
        {documents}

        TOTAL_SLIDES (including title slide):
        {slide_count}

        REQUIRED_CONTENT_SLIDES:
        {content_slide_count}

        Conversation history:
        {chat_history}

        Return exactly {content_slide_count} content slides.
        The first content slide should introduce the subject.
        The last content slide should conclude the presentation.
        """
    )
])

slide_planner = (
    planning_prompt
    | llm.with_structured_output(SlideDeck)
)


def plan_slides(state):

    total_slides = state["slide_count"]
    expected_content_slides = total_slides - 1

    if total_slides < 2:
        raise ValueError(
            "A presentation must contain at least two slides."
        )

    deck = slide_planner.invoke({
        "presentation_request": state["presentation_request"],
        "question": state["question"],
        "final_answer": state["final_answer"],
        "documents": state["documents"],
        "slide_count": total_slides,
        "content_slide_count": expected_content_slides,
        "chat_history": state.get("chat_history", [])
    })

    if len(deck.slides) != expected_content_slides:
        raise ValueError(
            f"Expected {expected_content_slides} content slides "
            f"plus one title slide, but the AI generated "
            f"{len(deck.slides)} content slides."
        )

    return {
        "slide_plan": [
            {
                "title": slide.title,
                "bullets": slide.bullets,
                "speaker_notes": slide.speaker_notes
            }
            for slide in deck.slides
        ],
        "deck_title": deck.title,
        "deck_subtitle": deck.subtitle
    }


# POWERPOINT GENERATOR
OUTPUT_DIR = Path("generated_presentations")

def generate_pptx(state):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / (
        f"presentation_{uuid.uuid4().hex[:10]}.pptx"
    )

    prs = Presentation()

    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    prs.core_properties.title = state["deck_title"]
    prs.core_properties.subject = state["presentation_request"]
    prs.core_properties.author = "Daniel Karimi"

    NAVY = RGBColor(20, 35, 65)
    BLUE = RGBColor(40, 110, 190)
    WHITE = RGBColor(255, 255, 255)
    LIGHT = RGBColor(248, 250, 253)
    GREY = RGBColor(55, 65, 81)

    # TITLE SLIDE
    title_slide = prs.slides.add_slide(
        prs.slide_layouts[6]
    )

    title_slide.background.fill.solid()
    title_slide.background.fill.fore_color.rgb = NAVY

    title_box = title_slide.shapes.add_textbox(
        Inches(1), Inches(2.2),
        Inches(11), Inches(1.2)
    )

    title_frame = title_box.text_frame
    title_frame.text = str(state["deck_title"])

    p = title_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE

    subtitle_box = title_slide.shapes.add_textbox(
        Inches(1), Inches(3.7),
        Inches(11), Inches(1)
    )

    subtitle_frame = subtitle_box.text_frame
    subtitle_frame.text = str(state["deck_subtitle"])

    p = subtitle_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(20)
    p.font.color.rgb = WHITE

    # CONTENT SLIDES
    for index, slide_data in enumerate(
        state["slide_plan"], start=1
    ):

        if not isinstance(slide_data["bullets"], list):
            raise TypeError("Bullets must be a list.")

        slide = prs.slides.add_slide(
            prs.slide_layouts[6]
        )

        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = LIGHT

        # Title
        title_box = slide.shapes.add_textbox(
            Inches(0.7), Inches(0.45),
            Inches(12), Inches(0.8)
        )

        title_box.text_frame.text = slide_data["title"]

        p = title_box.text_frame.paragraphs[0]
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = NAVY

        # Accent line
        line = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(0.7), Inches(1.35),
            Inches(11.9), Inches(0.04)
        )

        line.fill.solid()
        line.fill.fore_color.rgb = BLUE
        line.line.fill.background()

        # Content
        content_box = slide.shapes.add_textbox(
            Inches(1), Inches(1.8),
            Inches(11.2), Inches(4.8)
        )

        text_frame = content_box.text_frame
        text_frame.word_wrap = True

        for bullet in slide_data["bullets"]:

            p = (
                text_frame.paragraphs[0]
                if not text_frame.paragraphs[0].text
                else text_frame.add_paragraph()
            )

            p.text = str(bullet)
            p.level = 0
            p.font.size = Pt(21)
            p.font.color.rgb = GREY
            p.space_after = Pt(18)

        # Speaker notes
        notes = slide_data.get("speaker_notes", "")

        slide.notes_slide.notes_text_frame.text = str(notes)

        # Slide number
        footer = slide.shapes.add_textbox(
            Inches(11.8), Inches(7),
            Inches(0.8), Inches(0.3)
        )

        footer.text_frame.text = str(index + 1)

    # Save
    prs.save(str(output_path))

    # Reopen to verify file integrity
    check = Presentation(str(output_path))

    if len(check.slides) != state["slide_count"]:
        raise ValueError("Generated slide count is incorrect.")

    return {
        "output_path": str(output_path)
    }


# VALIDATE POWERPOINT
def validate_pptx(state):

    path = Path(state["output_path"])

    if not path.exists():
        return {
            "presentation_valid": False,
            "error": "PowerPoint file was not created."
        }

    try:

        # Check PPTX integrity
        with ZipFile(path, "r") as pptx:

            bad_file = pptx.testzip()

            if bad_file:
                raise ValueError(
                    f"Corrupted PowerPoint component: {bad_file}"
                )

            files = pptx.namelist()

            # Count slide XML files
            slide_files = [
                name for name in files
                if name.startswith("ppt/slides/slide")
                   and name.endswith(".xml")
                   and "/_rels/" not in name
            ]

            expected_slides = state["slide_count"]

            if len(slide_files) != expected_slides:
                raise ValueError(
                    f"Expected {expected_slides} slides, "
                    f"received {len(slide_files)}."
                )

            # Check speaker notes XML files
            notes_files = [
                name for name in files
                if name.startswith("ppt/notesSlides/notesSlide")
                   and name.endswith(".xml")
                   and "/_rels/" not in name
            ]

            expected_notes = expected_slides - 1

            if len(notes_files) < expected_notes:
                raise ValueError(
                    f"Expected at least {expected_notes} "
                    f"speaker notes files, "
                    f"received {len(notes_files)}."
                )

        return {
            "presentation_valid": True,
            "error": ""
        }

    except Exception as exc:

        return {
            "presentation_valid": False,
            "error": f"{type(exc).__name__}: {exc}"
        }