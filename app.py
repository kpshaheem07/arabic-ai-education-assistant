from pathlib import Path

from flask import Flask, render_template, request

from answer_evaluator import evaluate_answer


BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "public"),
    static_url_path="",
)
# Vercel Functions accept request bodies up to 4.5 MB.
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def is_allowed_image(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def home():
    grade_result = None
    grade_error = None
    caption_result = None
    caption_error = None

    grade_form = {
        "question": "",
        "reference_answer": "",
        "student_answer": "",
    }

    if request.method == "POST":
        action = request.form.get("action", "")

        if action == "grade":
            grade_form = {
                "question": request.form.get("question", "").strip(),
                "reference_answer": request.form.get("reference_answer", "").strip(),
                "student_answer": request.form.get("student_answer", "").strip(),
            }
            try:
                if not grade_form["question"]:
                    raise ValueError("Please enter the question.")
                grade_result = evaluate_answer(
                    grade_form["reference_answer"],
                    grade_form["student_answer"],
                )
            except ValueError as error:
                grade_error = str(error)

        elif action == "caption":
            image = request.files.get("image")
            if image is None or not image.filename:
                caption_error = "Please choose an image first."
            elif not is_allowed_image(image.filename):
                caption_error = "Choose a PNG, JPG, JPEG, or WEBP image."
            else:
                try:
                    # The image is processed in memory and is not saved on the server.
                    from captioning import generate_arabic_caption

                    caption_result = generate_arabic_caption(image.stream)
                except Exception as error:
                    caption_error = str(error)

    return render_template(
        "index.html",
        grade_result=grade_result,
        grade_error=grade_error,
        grade_form=grade_form,
        caption_result=caption_result,
        caption_error=caption_error,
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html",
        grade_result=None,
        grade_error=None,
        grade_form={"question": "", "reference_answer": "", "student_answer": ""},
        caption_result=None,
        caption_error="The image is too large. Please choose an image smaller than 4 MB.",
    ), 413


if __name__ == "__main__":
    # This is for learning and local development. Use a production server when deployed.
    app.run(debug=True)
